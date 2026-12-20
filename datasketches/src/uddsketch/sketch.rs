// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::fmt;

use crate::codec::BytesReader;
use crate::error::Error;
use crate::uddsketch::DEFAULT_ALPHA;
use crate::uddsketch::DEFAULT_MAX_BUCKETS;
use crate::uddsketch::MAX_MAX_BUCKETS;
use crate::uddsketch::MIN_ALPHA;
use crate::uddsketch::MIN_MAX_BUCKETS;
use crate::uddsketch::mapping::Mapping;
use crate::uddsketch::serialization::deserialize_sketch;
use crate::uddsketch::serialization::serialize_sketch;
use crate::uddsketch::store::Bucket;
use crate::uddsketch::store::BucketStore;
use crate::uddsketch::store::key_at_rank_in_slice;
use crate::uddsketch::store::seek_back;
use crate::uddsketch::store::seek_front;

/// Uniform DDSketch (`UDDSketch`) for reproducible quantile estimation with a relative value error
/// bound.
///
/// See the [module-level documentation](crate::uddsketch) for algorithm details and reproducibility
/// guarantees.
#[derive(Clone)]
pub struct UddSketch {
    max_buckets: u32,
    mapping: Mapping,
    num_collapses: u8,
    total_weight: u64,
    zero_weight: u64,
    min: f64,
    max: f64,
    neg: BucketStore,
    pos: BucketStore,
}

impl fmt::Debug for UddSketch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UddSketch")
            .field("max_buckets", &self.max_buckets)
            .field("initial_alpha", &self.initial_alpha())
            .field("alpha", &self.alpha())
            .field("num_collapses", &self.num_collapses)
            .field("is_empty", &self.is_empty())
            .field("total_weight", &self.total_weight)
            .field("zero_weight", &self.zero_weight)
            .field("num_retained", &self.num_retained())
            .field("min_value", &self.min_value())
            .field("max_value", &self.max_value())
            .finish()
    }
}

impl Default for UddSketch {
    /// Creates a sketch with `max_buckets = 512` and `initial_alpha = 0.01`.
    fn default() -> Self {
        Self::new(DEFAULT_MAX_BUCKETS, DEFAULT_ALPHA).unwrap()
    }
}

impl UddSketch {
    /// Creates an empty sketch with the given bucket budget and initial relative accuracy target.
    ///
    /// `max_buckets` bounds the combined number of retained negative and positive buckets; exact
    /// zeros are tracked in a dedicated counter without consuming a bucket slot.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidArgument`](crate::error::ErrorKind::InvalidArgument) if `max_buckets` is
    /// outside `4..=67_108_864` (`2^26`) or `initial_alpha` is NaN or outside `[1e-12, 1.0)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use datasketches::uddsketch::UddSketch;
    ///
    /// let sketch = UddSketch::new(512, 0.01)?;
    /// assert_eq!(sketch.max_buckets(), 512);
    /// assert_eq!(sketch.initial_alpha(), 0.01);
    /// # Ok::<(), datasketches::error::Error>(())
    /// ```
    pub fn new(max_buckets: u32, initial_alpha: f64) -> Result<Self, Error> {
        if !(MIN_MAX_BUCKETS..=MAX_MAX_BUCKETS).contains(&max_buckets) {
            return Err(Error::invalid_argument(format!(
                "max_buckets must be in [{MIN_MAX_BUCKETS}, {MAX_MAX_BUCKETS}], got {max_buckets}"
            )));
        }
        if !(MIN_ALPHA..1.0).contains(&initial_alpha) {
            return Err(Error::invalid_argument(format!(
                "initial_alpha must be in [{MIN_ALPHA}, 1.0), got {initial_alpha}"
            )));
        }

        Ok(Self::from_parts(
            max_buckets,
            Mapping::new(initial_alpha),
            0,
            0,
            0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            BucketStore::default(),
            BucketStore::default(),
        ))
    }

    /// Returns the maximum number of nonzero buckets retained by this sketch.
    pub fn max_buckets(&self) -> u32 {
        self.max_buckets
    }

    /// Returns the configured initial relative error parameter before any uniform collapses.
    pub fn initial_alpha(&self) -> f64 {
        self.mapping.initial_alpha()
    }

    /// Returns the effective algorithmic relative value error bound at the current collapse level.
    ///
    /// Equal to [`initial_alpha`](Self::initial_alpha) until a uniform collapse occurs, after which
    /// each collapse updates `alpha` via `2 * alpha / (1 + alpha^2)`. Nonzero quantile estimates
    /// satisfy `abs(estimate - value) <= sketch.alpha() * abs(value)` up to `f64` rounding and
    /// subnormal quantization near zero.
    pub fn alpha(&self) -> f64 {
        self.mapping.alpha_at_level(self.num_collapses)
    }

    /// Returns the number of uniform collapses performed on this sketch.
    pub fn num_collapses(&self) -> u8 {
        self.num_collapses
    }

    /// Returns `true` if this sketch has not observed any finite values.
    pub fn is_empty(&self) -> bool {
        self.total_weight == 0
    }

    /// Returns the total accumulated stream weight across negative, zero, and positive values.
    pub fn total_weight(&self) -> u64 {
        self.total_weight
    }

    /// Returns the accumulated stream weight of exact zero (`0.0` and `-0.0`) values.
    pub fn zero_weight(&self) -> u64 {
        self.zero_weight
    }

    /// Returns the number of nonzero buckets currently retained (`<= max_buckets()`).
    pub fn num_retained(&self) -> usize {
        self.neg.len() + self.pos.len()
    }

    /// Returns the minimum finite value seen by this sketch, or `None` if it is empty.
    pub fn min_value(&self) -> Option<f64> {
        if self.is_empty() {
            None
        } else {
            Some(self.min)
        }
    }

    /// Returns the maximum finite value seen by this sketch, or `None` if it is empty.
    pub fn max_value(&self) -> Option<f64> {
        if self.is_empty() {
            None
        } else {
            Some(self.max)
        }
    }

    /// Returns an estimate of heap memory currently allocated by this sketch in bytes.
    pub fn estimated_size(&self) -> usize {
        self.neg.estimated_size() + self.pos.estimated_size()
    }

    /// Resets this sketch to its empty state while retaining configuration and allocated capacity.
    pub fn reset(&mut self) {
        self.num_collapses = 0;
        self.total_weight = 0;
        self.zero_weight = 0;
        self.min = f64::INFINITY;
        self.max = f64::NEG_INFINITY;
        self.neg.reset();
        self.pos.reset();
    }

    /// Updates this sketch with a single observation of `value`.
    ///
    /// [`f64::NAN`], [`f64::INFINITY`], and [`f64::NEG_INFINITY`] values are ignored. Negative zero
    /// (`-0.0`) is canonicalized to `0.0`.
    ///
    /// # Panics
    ///
    /// Panics without modifying the sketch if the total stream weight would exceed [`u64::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use datasketches::uddsketch::UddSketch;
    ///
    /// let mut sketch = UddSketch::default();
    /// sketch.update(42.0);
    /// assert_eq!(sketch.total_weight(), 1);
    /// ```
    #[inline]
    pub fn update(&mut self, value: f64) {
        self.update_with_weight(value, 1);
    }

    /// Updates this sketch with `value` repeated `weight` times.
    ///
    /// [`f64::NAN`], [`f64::INFINITY`], and [`f64::NEG_INFINITY`] values are ignored, and a
    /// `weight` of `0` is a no-op. Negative zero (`-0.0`) is canonicalized to `0.0`.
    ///
    /// # Panics
    ///
    /// Panics without modifying the sketch if the total stream weight would exceed [`u64::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use datasketches::uddsketch::UddSketch;
    ///
    /// let mut sketch = UddSketch::default();
    /// sketch.update_with_weight(10.0, 5);
    /// assert_eq!(sketch.total_weight(), 5);
    /// ```
    pub fn update_with_weight(&mut self, value: f64, weight: u64) {
        if !value.is_finite() || weight == 0 {
            return;
        }
        let next_total = self
            .total_weight
            .checked_add(weight)
            .expect("total stream weight overflow");

        let canonical = if value == 0.0 { 0.0 } else { value };
        self.total_weight = next_total;
        self.min = self.min.min(canonical);
        self.max = self.max.max(canonical);

        if canonical == 0.0 {
            self.zero_weight += weight;
            return;
        }

        let key = self
            .mapping
            .key_at_level(canonical.abs(), self.num_collapses);
        let store = if canonical > 0.0 {
            &mut self.pos
        } else {
            &mut self.neg
        };
        store.insert(key, weight);

        self.enforce_budget();
    }

    /// Merges `other` into `self`.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidArgument`](crate::error::ErrorKind::InvalidArgument) without modifying
    /// `self` if `self` and `other` have different `max_buckets` or `initial_alpha`, or if the
    /// combined stream weight would exceed [`u64::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use datasketches::uddsketch::UddSketch;
    ///
    /// let mut left = UddSketch::new(256, 0.01)?;
    /// let mut right = UddSketch::new(256, 0.01)?;
    /// left.update(1.0);
    /// right.update(100.0);
    /// left.merge(&right)?;
    /// assert_eq!(left.total_weight(), 2);
    /// # Ok::<(), datasketches::error::Error>(())
    /// ```
    pub fn merge(&mut self, other: &Self) -> Result<(), Error> {
        if self.max_buckets != other.max_buckets {
            return Err(Error::invalid_argument(format!(
                "cannot merge UDDSketch instances with different max_buckets: expected {}, got {}",
                self.max_buckets, other.max_buckets
            )));
        }
        if self.initial_alpha().to_bits() != other.initial_alpha().to_bits() {
            return Err(Error::invalid_argument(format!(
                "cannot merge UDDSketch instances with different initial_alpha: expected {}, got {}",
                self.initial_alpha(),
                other.initial_alpha()
            )));
        }

        if other.is_empty() {
            return Ok(());
        }
        let next_total = self
            .total_weight
            .checked_add(other.total_weight)
            .ok_or_else(|| Error::invalid_argument("total stream weight overflow"))?;

        if self.is_empty() {
            self.num_collapses = other.num_collapses;
            self.total_weight = other.total_weight;
            self.zero_weight = other.zero_weight;
            self.min = other.min;
            self.max = other.max;
            self.neg.clone_from_store(&other.neg);
            self.pos.clone_from_store(&other.pos);
            return Ok(());
        }

        let target_level = self.num_collapses.max(other.num_collapses);
        let self_shift = target_level - self.num_collapses;
        let other_shift = target_level - other.num_collapses;

        self.neg
            .merge_collapsed(self_shift, &other.neg, other_shift);
        self.pos
            .merge_collapsed(self_shift, &other.pos, other_shift);
        self.num_collapses = target_level;
        self.total_weight = next_total;
        self.zero_weight += other.zero_weight;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);

        self.enforce_budget();
        Ok(())
    }

    /// Returns the approximate lower discrete quantile for `rank` in `[0.0, 1.0]`.
    ///
    /// Selects the bucket containing zero-based sorted item `floor(rank * (total_weight - 1))`
    /// using the standard `f64` product when `total_weight <= 2^53` and exact integer significand
    /// scaling when `total_weight > 2^53`. Ranks `0.0` and `1.0` return
    /// [`min_value`](Self::min_value) and [`max_value`](Self::max_value), ranks falling within the
    /// zero bucket return `0.0`, and interior nonzero bucket estimates are clamped to
    /// `[min_value, max_value]`. Returns `Ok(None)` if the sketch is empty.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidArgument`](crate::error::ErrorKind::InvalidArgument) if `rank` is NaN or
    /// outside `[0.0, 1.0]`, even if the sketch is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use datasketches::uddsketch::UddSketch;
    ///
    /// let mut sketch = UddSketch::default();
    /// for v in [-10.0, 0.0, 20.0] {
    ///     sketch.update(v);
    /// }
    /// assert_eq!(sketch.quantile(0.0)?, Some(-10.0));
    /// assert_eq!(sketch.quantile(0.5)?, Some(0.0));
    /// assert_eq!(sketch.quantile(1.0)?, Some(20.0));
    /// # Ok::<(), datasketches::error::Error>(())
    /// ```
    pub fn quantile(&self, rank: f64) -> Result<Option<f64>, Error> {
        check_rank(rank)?;
        if self.is_empty() {
            return Ok(None);
        }
        Ok(Some(self.quantile_unchecked(rank)))
    }

    /// Returns approximate lower discrete quantiles for each normalized rank in `ranks`.
    ///
    /// Returns `Ok(None)` if the sketch is empty. Otherwise, an empty `ranks` slice returns
    /// `Ok(Some(vec![]))`.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidArgument`](crate::error::ErrorKind::InvalidArgument) if any rank is NaN or
    /// outside `[0.0, 1.0]`, even if the sketch is empty.
    pub fn quantiles(&self, ranks: &[f64]) -> Result<Option<Vec<f64>>, Error> {
        for &rank in ranks {
            check_rank(rank)?;
        }
        if self.is_empty() {
            return Ok(None);
        }
        // A request with at most one interior rank gains nothing from a shared walk.
        if ranks
            .iter()
            .filter(|&&rank| rank != 0.0 && rank != 1.0)
            .count()
            <= 1
        {
            return Ok(Some(
                ranks
                    .iter()
                    .map(|&rank| self.quantile_unchecked(rank))
                    .collect(),
            ));
        }
        Ok(Some(self.quantiles_batched(ranks)))
    }

    /// Returns estimates for `ranks` on a non-empty sketch, for requests with at least two
    /// interior ranks. Kept out of line so the scalar path in [`quantiles`](Self::quantiles) stays
    /// small.
    #[inline(never)]
    fn quantiles_batched(&self, ranks: &[f64]) -> Vec<f64> {
        if self.min == self.max {
            return vec![self.min; ranks.len()];
        }

        let total_weight = self.total_weight;
        let mut estimates = vec![0.0; ranks.len()];
        if ranks.is_sorted() {
            // Exact endpoints sit at the ends of a nondecreasing request.
            let start = ranks.partition_point(|&rank| rank == 0.0);
            let end = ranks.partition_point(|&rank| rank < 1.0);
            estimates[..start].fill(self.min);
            estimates[end..].fill(self.max);
            let interior = &ranks[start..end];
            self.resolve_quantile_targets(
                interior.len(),
                |j| (lower_quantile_index(interior[j], total_weight), start + j),
                &mut estimates,
            );
        } else {
            let mut targets = Vec::with_capacity(ranks.len());
            for (index, &rank) in ranks.iter().enumerate() {
                if rank == 0.0 {
                    estimates[index] = self.min;
                } else if rank == 1.0 {
                    estimates[index] = self.max;
                } else {
                    targets.push((lower_quantile_index(rank, total_weight), index));
                }
            }
            targets.sort_unstable_by_key(|&(target, _)| target);
            self.resolve_quantile_targets(targets.len(), |j| targets[j], &mut estimates);
        }
        estimates
    }

    /// Serializes this sketch into bytes in the DataSketches UDDSketch binary format.
    ///
    /// This format is experimental. See the [module documentation](crate::uddsketch#serialization)
    /// for format compatibility notes.
    ///
    /// # Examples
    ///
    /// ```
    /// use datasketches::uddsketch::UddSketch;
    ///
    /// let mut sketch = UddSketch::new(256, 0.01)?;
    /// sketch.update(3.5);
    /// let bytes = sketch.serialize();
    /// let decoded = UddSketch::deserialize(&bytes)?;
    /// assert_eq!(decoded.total_weight(), 1);
    /// # Ok::<(), datasketches::error::Error>(())
    /// ```
    pub fn serialize(&self) -> Vec<u8> {
        serialize_sketch(self)
    }

    /// Deserializes a sketch from the DataSketches UDDSketch binary format.
    ///
    /// The input slice must contain exactly one serialized image. Use [`Self::deserialize_frame`]
    /// to decode a single frame from a concatenated or padded buffer.
    ///
    /// This format is experimental. See the [module documentation](crate::uddsketch#serialization)
    /// for format compatibility notes.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidData`](crate::error::ErrorKind::InvalidData) if the image is
    /// truncated, malformed, violates the sketch's invariants, or contains trailing bytes. The
    /// header must be supported and buckets must satisfy ordering, count, budget, and extrema
    /// invariants.
    pub fn deserialize(bytes: &[u8]) -> Result<Self, Error> {
        BytesReader::decode_complete(bytes, "UDDSketch", deserialize_sketch)
    }

    /// Deserializes one self-delimiting sketch frame from the front of `bytes`, returning the
    /// decoded sketch and the remaining unread bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidData`](crate::error::ErrorKind::InvalidData) if the leading
    /// frame is truncated, malformed, or violates the sketch's invariants.
    pub fn deserialize_frame(bytes: &[u8]) -> Result<(Self, &[u8]), Error> {
        BytesReader::decode_frame(bytes, deserialize_sketch)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_parts(
        max_buckets: u32,
        mapping: Mapping,
        num_collapses: u8,
        total_weight: u64,
        zero_weight: u64,
        min: f64,
        max: f64,
        neg: BucketStore,
        pos: BucketStore,
    ) -> Self {
        Self {
            max_buckets,
            mapping,
            num_collapses,
            total_weight,
            zero_weight,
            min,
            max,
            neg,
            pos,
        }
    }

    pub(super) fn neg_store(&self) -> &BucketStore {
        &self.neg
    }

    pub(super) fn pos_store(&self) -> &BucketStore {
        &self.pos
    }

    fn enforce_budget(&mut self) {
        let budget = self.max_buckets as usize;
        while self.neg.len() + self.pos.len() > budget {
            self.neg.collapse(1);
            self.pos.collapse(1);
            self.num_collapses += 1;
        }
    }

    /// Writes estimates for `count` `(target, output index)` pairs that `target_at` yields in
    /// ascending target order into `estimates`, which must hold `0.0` at every listed index.
    ///
    /// Each store is walked at most once: targets in the lower half of its weight from the front
    /// and the rest from the back, so no target is reached by a longer walk than
    /// [`quantile_unchecked`](Self::quantile_unchecked) takes.
    fn resolve_quantile_targets(
        &self,
        count: usize,
        target_at: impl Fn(usize) -> (u64, usize),
        estimates: &mut [f64],
    ) {
        // First position in `from..count` whose target is at least `bound`.
        let first_at_least = |from: usize, bound: u64| {
            let (mut lo, mut hi) = (from, count);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if target_at(mid).0 < bound {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        let neg_weight = self.neg.total_weight();
        let pos_weight = self.pos.total_weight();
        let zero_end = neg_weight + self.zero_weight;
        let neg_end = if neg_weight == 0 {
            0
        } else {
            first_at_least(0, neg_weight)
        };
        let pos_start = if self.zero_weight == 0 {
            neg_end
        } else {
            first_at_least(neg_end, zero_end)
        };
        // Targets in `neg_end..pos_start` fall in the zero bucket, whose estimates start at `0.0`.

        if neg_end > 0 {
            // Negative magnitudes are stored in ascending `abs(x)` order, which is descending
            // signed order; invert the zero-based rank within the negative partition.
            let magnitude_at = |j: usize| {
                let (target, index) = target_at(j);
                (neg_weight - 1 - target, index)
            };
            let split = first_at_least(0, neg_weight - 1 - neg_weight / 2).min(neg_end);
            let buckets = self.neg.sorted_buckets();
            let mut sink = EstimateSink::new(self, true);
            walk_front(
                buckets,
                (split..neg_end).rev().map(magnitude_at),
                &mut sink,
                estimates,
            );
            walk_back(
                buckets,
                neg_weight,
                (0..split).map(magnitude_at),
                &mut sink,
                estimates,
            );
            sink.flush(estimates);
        }
        if pos_start < count {
            let local_at = |j: usize| {
                let (target, index) = target_at(j);
                (target - zero_end, index)
            };
            let split = first_at_least(pos_start, zero_end + pos_weight / 2 + 1);
            let buckets = self.pos.sorted_buckets();
            let mut sink = EstimateSink::new(self, false);
            walk_front(
                buckets,
                (pos_start..split).map(local_at),
                &mut sink,
                estimates,
            );
            walk_back(
                buckets,
                pos_weight,
                (split..count).rev().map(local_at),
                &mut sink,
                estimates,
            );
            sink.flush(estimates);
        }
    }

    fn quantile_unchecked(&self, rank: f64) -> f64 {
        if rank == 0.0 || self.min == self.max {
            return self.min;
        }
        if rank == 1.0 {
            return self.max;
        }

        let target = lower_quantile_index(rank, self.total_weight);
        let neg_weight = self.neg.total_weight();
        if target < neg_weight {
            // Negative magnitudes are stored in ascending `abs(x)` order, which is descending
            // signed order; invert the zero-based rank within the negative partition.
            let mag_rank = neg_weight - 1 - target;
            let key = key_at_rank_in_slice(self.neg.sorted_buckets(), neg_weight, mag_rank);
            let estimate = -self.mapping.value_at_level(key, self.num_collapses);
            estimate.clamp(self.min, self.max)
        } else if target < neg_weight + self.zero_weight {
            0.0
        } else {
            let pos_rank = target - neg_weight - self.zero_weight;
            let key =
                key_at_rank_in_slice(self.pos.sorted_buckets(), self.pos.total_weight(), pos_rank);
            let estimate = self.mapping.value_at_level(key, self.num_collapses);
            estimate.clamp(self.min, self.max)
        }
    }
}

/// Most distinct bucket keys an [`EstimateSink`] evaluates together.
const ESTIMATE_LANES: usize = 16;

/// Turns `(bucket key, output index)` pairs from one store into clamped estimates, evaluating
/// up to [`ESTIMATE_LANES`] distinct keys at a time.
struct EstimateSink {
    mapping: Mapping,
    num_collapses: u8,
    negate: bool,
    min: f64,
    max: f64,
    keys: [i64; ESTIMATE_LANES],
    num_keys: usize,
    /// Output index and `keys` slot of each pending estimate.
    pending: [(usize, u8); ESTIMATE_LANES],
    num_pending: usize,
}

impl EstimateSink {
    fn new(sketch: &UddSketch, negate: bool) -> Self {
        Self {
            mapping: sketch.mapping,
            num_collapses: sketch.num_collapses,
            negate,
            min: sketch.min,
            max: sketch.max,
            keys: [0; ESTIMATE_LANES],
            num_keys: 0,
            pending: [(0, 0); ESTIMATE_LANES],
            num_pending: 0,
        }
    }

    /// Queues the estimate for bucket `key` at `estimates[index]`. Consecutive pushes of the same
    /// key share one evaluation.
    #[inline(always)]
    fn push(&mut self, key: i64, index: usize, estimates: &mut [f64]) {
        if self.num_pending == ESTIMATE_LANES {
            self.flush(estimates);
        }
        if self.num_keys == 0 || self.keys[self.num_keys - 1] != key {
            self.keys[self.num_keys] = key;
            self.num_keys += 1;
        }
        self.pending[self.num_pending] = (index, (self.num_keys - 1) as u8);
        self.num_pending += 1;
    }

    /// Writes every queued estimate.
    fn flush(&mut self, estimates: &mut [f64]) {
        match self.num_keys {
            0 => return,
            1 => self.write::<1>(estimates),
            2 => self.write::<2>(estimates),
            3..=4 => self.write::<4>(estimates),
            5..=8 => self.write::<8>(estimates),
            _ => self.write::<ESTIMATE_LANES>(estimates),
        }
        self.num_keys = 0;
        self.num_pending = 0;
    }

    /// Evaluates the first `K` key slots and writes the pending estimates; slots past `num_keys`
    /// repeat the first key so every lane holds a valid input.
    #[inline(always)]
    fn write<const K: usize>(&self, estimates: &mut [f64]) {
        let keys: [i64; K] = std::array::from_fn(|i| {
            if i < self.num_keys {
                self.keys[i]
            } else {
                self.keys[0]
            }
        });
        let values = self.mapping.values_at_level(keys, self.num_collapses);
        for &(index, slot) in &self.pending[..self.num_pending] {
            let magnitude = values[usize::from(slot)];
            let signed = if self.negate { -magnitude } else { magnitude };
            estimates[index] = signed.clamp(self.min, self.max);
        }
    }
}

/// Feeds `sink` the bucket key holding each store-local target, given in ascending order.
#[inline(always)]
fn walk_front(
    buckets: &[Bucket],
    targets: impl Iterator<Item = (u64, usize)>,
    sink: &mut EstimateSink,
    estimates: &mut [f64],
) {
    let (mut rest, mut acc, mut key) = (buckets, 0, 0);
    for (target, index) in targets {
        if target >= acc {
            key = seek_front(&mut rest, &mut acc, target);
        }
        sink.push(key, index, estimates);
    }
}

/// Feeds `sink` the bucket key holding each store-local target, given in descending order.
#[inline(always)]
fn walk_back(
    buckets: &[Bucket],
    total_weight: u64,
    targets: impl Iterator<Item = (u64, usize)>,
    sink: &mut EstimateSink,
    estimates: &mut [f64],
) {
    let (mut rest, mut rem, mut key) = (buckets, total_weight, 0);
    for (target, index) in targets {
        if target < rem {
            key = seek_back(&mut rest, &mut rem, target);
        }
        sink.push(key, index, estimates);
    }
}

#[inline]
fn check_rank(rank: f64) -> Result<(), Error> {
    if !(0.0..=1.0).contains(&rank) {
        return Err(Error::invalid_argument(format!(
            "rank must be in [0.0, 1.0], got {rank}"
        )));
    }
    Ok(())
}

const MAX_EXACT_F64_INT: u64 = (1_u64 << 53) - 1;

/// Computes `floor(rank * (total_weight - 1))` for `rank in (0.0, 1.0)` and `total_weight >= 1`,
/// using the standard `f64` product when `total_weight - 1 <= 2^53 - 1` (matching `DdSketch`,
/// `KllSketch`, `ReqSketch`, and `TDigest`) and exact `u128` IEEE-754 significand scaling above
/// `2^53 - 1`.
fn lower_quantile_index(rank: f64, total_weight: u64) -> u64 {
    let last = total_weight - 1;
    if rank <= 0.0 || last == 0 {
        return 0;
    }
    if rank >= 1.0 {
        return last;
    }
    if last <= MAX_EXACT_F64_INT {
        return ((rank * (last as f64)).floor() as u64).min(last);
    }

    let bits = rank.to_bits();
    let biased_exp = ((bits >> 52) & 0x7ff) as u32;
    if biased_exp == 0 {
        return 0;
    }
    // A normal rank equals its 53-bit significand times 2^(biased_exp - 1075).
    let significand = (bits & 0x000f_ffff_ffff_ffff) | (1_u64 << 52);
    let product = u128::from(significand) * u128::from(last);
    let shift = 1075 - biased_exp;
    if shift >= 128 {
        0
    } else {
        ((product >> shift) as u64).min(last)
    }
}
