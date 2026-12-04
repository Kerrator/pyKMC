//! Persistent workers split the dynamic neighbor list into contiguous intervals.
//! Knot interpolation and force evaluation run on those workers. The calling
//! thread waits for every reply before reducing in the original neighbor order.

use super::{norm_sq, positive, subtract, Pair, Table, Vec3, INVALID, NON_FINITE};
use std::{
    mem,
    sync::{mpsc, Arc},
    thread::{self, JoinHandle},
};

pub(super) struct Value {
    pub i: usize,
    pub j: usize,
    pub vector: Vec3, // direction on the first pass, force on i on the second
    pub rho: f64,
    pub phi: f64,
    density_derivative: f64,
    pair_derivative: f64,
}

enum Job {
    Sample(
        Arc<Vec<Pair>>,
        std::ops::Range<usize>,
        Arc<Vec<Vec3>>,
        Vec<Value>,
    ),
    Forces(Arc<Vec<f64>>, Vec<Value>),
}

struct Reply {
    values: Vec<Value>,
    status: Result<(), i32>,
}

struct Worker {
    send: Option<mpsc::Sender<Job>>,
    receive: mpsc::Receiver<Reply>,
    thread: Option<JoinHandle<()>>,
    values: Vec<Value>,
    last_count: usize,
}

impl Drop for Worker {
    fn drop(&mut self) {
        drop(self.send.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn sample_pairs(
    pairs: &[Pair],
    displacement: &[Vec3],
    cutoff_sq: f64,
    density: &Table,
    rphi: &Table,
    values: &mut Vec<Value>,
) -> Result<(), i32> {
    values.clear();
    for pair in pairs {
        let (i, j) = (pair.i, pair.j);
        let dd = subtract(displacement[i], displacement[j]);
        let d = std::array::from_fn(|k| pair.initial_separation[k] + dd[k]);
        let rsq = norm_sq(d);
        if rsq >= cutoff_sq {
            continue;
        }
        if !positive(rsq) {
            return Err(NON_FINITE);
        }
        let r = rsq.sqrt();
        let inverse = 1.0 / r;
        let (index, p) = density.interval(r);
        let (rho, density_derivative) = density.sample(index, p);
        let (rphi_value, rphi_derivative) = rphi.sample(index, p);
        let phi = rphi_value * inverse;
        values.push(Value {
            i,
            j,
            vector: d.map(|x| x * inverse),
            rho,
            phi,
            density_derivative,
            pair_derivative: rphi_derivative * inverse - phi * inverse,
        });
    }
    Ok(())
}

impl Worker {
    fn new(
        index: usize,
        pair_capacity: usize,
        cutoff_sq: f64,
        density: Arc<Table>,
        rphi: Arc<Table>,
    ) -> Result<Self, i32> {
        let (send, jobs) = mpsc::channel::<Job>();
        let (complete, receive) = mpsc::channel();
        let values = Vec::with_capacity(pair_capacity);
        let thread = thread::Builder::new()
            .name(format!("eam-force-{index}"))
            .spawn(move || {
                while let Ok(job) = jobs.recv() {
                    // The input Arc is dropped before sending the reply; the owner then
                    // has exclusive access again, without copying a full geometry.
                    let reply = match job {
                        Job::Sample(pairs, range, x, mut values) => {
                            let status = sample_pairs(
                                &pairs[range],
                                &x,
                                cutoff_sq,
                                &density,
                                &rphi,
                                &mut values,
                            );
                            Reply { values, status }
                        }
                        Job::Forces(fp, mut values) => {
                            for v in &mut values {
                                let multiplier = -(fp[v.i] * v.density_derivative
                                    + fp[v.j] * v.density_derivative
                                    + v.pair_derivative);
                                for k in 0..3 {
                                    v.vector[k] *= multiplier;
                                }
                            }
                            Reply {
                                values,
                                status: Ok(()),
                            }
                        }
                    };
                    if complete.send(reply).is_err() {
                        break;
                    }
                }
            })
            .map_err(|_| INVALID)?;
        Ok(Self {
            send: Some(send),
            receive,
            thread: Some(thread),
            values,
            last_count: 0,
        })
    }
}

pub(super) struct ForcePool {
    workers: Vec<Worker>,
}

impl ForcePool {
    pub fn new(
        count: usize,
        pair_count: usize,
        cutoff_sq: f64,
        density: &Arc<Table>,
        rphi: &Arc<Table>,
    ) -> Result<Self, i32> {
        let mut workers = Vec::with_capacity(count);
        // Exact balanced partition: 9 pairs and 8 workers gives 2,1,1,...,1.
        let (width, remainder) = (pair_count / count, pair_count % count);
        for id in 0..count {
            workers.push(Worker::new(
                id,
                width + usize::from(id < remainder),
                cutoff_sq,
                Arc::clone(density),
                Arc::clone(rphi),
            )?);
        }
        Ok(Self { workers })
    }

    fn execute(&mut self, job: impl Fn(usize, Vec<Value>) -> Job) -> Result<(), i32> {
        for (id, w) in self.workers.iter_mut().enumerate() {
            let work = job(id, mem::take(&mut w.values));
            w.send
                .as_ref()
                .ok_or(INVALID)?
                .send(work)
                .map_err(|_| INVALID)?;
        }
        let mut status = Ok(());
        for w in &mut self.workers {
            match w.receive.recv() {
                Ok(reply) => {
                    w.values = reply.values;
                    status = status.and(reply.status);
                }
                Err(_) => status = Err(INVALID),
            }
        }
        status
    }

    pub fn sample(
        &mut self,
        pairs: &Arc<Vec<Pair>>,
        displacement: &Arc<Vec<Vec3>>,
    ) -> Result<(), i32> {
        let count = self.len();
        let (width, remainder) = (pairs.len() / count, pairs.len() % count);
        self.execute(|id, buffer| {
            let first = width * id + id.min(remainder);
            let last = first + width + usize::from(id < remainder);
            Job::Sample(
                Arc::clone(pairs),
                first..last,
                Arc::clone(displacement),
                buffer,
            )
        })
    }

    pub fn forces(&mut self, derivatives: &Arc<Vec<f64>>) -> Result<(), i32> {
        self.execute(|_, buffer| Job::Forces(Arc::clone(derivatives), buffer))
    }

    // Record each worker's pair count for eam_worker_pairs, once the call that
    // computed them has been accepted.
    pub fn commit_counts(&mut self) {
        for w in &mut self.workers {
            w.last_count = w.values.len();
        }
    }

    pub fn len(&self) -> usize {
        self.workers.len()
    }

    pub fn counts(&self) -> impl Iterator<Item = usize> + '_ {
        self.workers.iter().map(|w| w.last_count)
    }

    pub fn values(&self) -> impl Iterator<Item = &Value> {
        self.workers.iter().flat_map(|w| &w.values)
    }
}
