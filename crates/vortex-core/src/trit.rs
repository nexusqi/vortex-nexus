use serde::{Deserialize, Serialize};

use crate::error::CoreError;

/// Single balanced ternary lane state encoded across `(nz, sign)` bitplanes.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Trit {
    /// `nz = 0, sign = 0` -> physical disconnect (Zero-Skip)
    Zero,
    /// `nz = 1, sign = 0` -> `+1`
    PosOne,
    /// `nz = 1, sign = 1` -> `-1`
    NegOne,
    /// `nz = 0, sign = 1` -> reserved in-band hardware control/trap token (`EpochSwitch` / `NaN`)
    ControlTrap,
}

/// Dual-rail 64-lane balanced ternary bitplane.
///
/// Encoding per bit `i` in `0..64`:
/// - `nz = 1, sign = 0` -> `+1`
/// - `nz = 1, sign = 1` -> `-1`
/// - `nz = 0, sign = 0` -> `0` (Zero-Skip)
/// - `nz = 0, sign = 1` -> Hardware Trap (`EpochSwitch` / `NaN`)
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct TritPlane64 {
    pub nz: u64,
    pub sign: u64,
}

/// Result of a single 64-lane `tdot_zskip_64` operation.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TdotResult {
    pub sum: i16,
    pub zero_skipped: bool,
    pub trap: bool,
}

/// Multiplierless dual-rail ternary dot product with Zero-Skip and Hardware Trap detection.
///
/// Returns `(dot_sum, zero_skipped, trap)`.
#[inline]
pub fn tdot_zskip_64(w_nz: u64, w_sign: u64, s_nz: u64, s_sign: u64) -> (i16, bool, bool) {
    let trap = ((!w_nz) & w_sign) != 0;
    let active = w_nz & s_nz;
    if active == 0 {
        return (0, true, trap); // Zero-skipped! 0 ALU accumulation cycles.
    }
    let prod_sign = w_sign ^ s_sign;
    let pos = (active & (!prod_sign)).count_ones() as i16;
    let neg = (active & prod_sign).count_ones() as i16;
    (pos - neg, false, trap)
}

/// Evaluates a slice of 64-lane ternary bitplanes using `tdot_zskip_64`.
///
/// Returns `(total_sum, zero_skipped_blocks, any_trap)`.
pub fn tdot_zskip_slice(
    weights: &[TritPlane64],
    states: &[TritPlane64],
) -> Result<(i32, usize, bool), CoreError> {
    if weights.len() != states.len() {
        return Err(CoreError::LengthMismatch {
            weights: weights.len(),
            states: states.len(),
        });
    }

    let mut total: i32 = 0;
    let mut skipped_blocks: usize = 0;
    let mut any_trap = false;

    for (w, s) in weights.iter().zip(states.iter()) {
        let state_trap = s.has_trap();
        let (dot, skipped, weight_trap) = tdot_zskip_64(w.nz, w.sign, s.nz, s.sign);
        if skipped {
            skipped_blocks += 1;
        }
        if weight_trap || state_trap {
            any_trap = true;
        }
        total += dot as i32;
    }

    Ok((total, skipped_blocks, any_trap))
}

impl TritPlane64 {
    pub const ZERO: Self = Self { nz: 0, sign: 0 };

    #[inline]
    pub const fn new(nz: u64, sign: u64) -> Self {
        Self { nz, sign }
    }

    /// Constructs a `TritPlane64` and rejects any reserved hardware trap bits (`nz == 0 && sign == 1`).
    #[inline]
    pub fn checked_new(nz: u64, sign: u64) -> Result<Self, CoreError> {
        let plane = Self { nz, sign };
        let traps = plane.trap_mask();
        if traps != 0 {
            return Err(CoreError::HardwareTrapDetected { lane_mask: traps });
        }
        Ok(plane)
    }

    /// Canonical in-band control/trap token representing an `EpochSwitch` barrier.
    #[inline]
    pub const fn epoch_switch_token() -> Self {
        Self { nz: 0, sign: 1 }
    }

    /// Bitmask of lanes containing the reserved hardware trap (`nz == 0 && sign == 1`).
    #[inline]
    pub const fn trap_mask(&self) -> u64 {
        (!self.nz) & self.sign
    }

    #[inline]
    pub const fn has_trap(&self) -> bool {
        self.trap_mask() != 0
    }

    #[inline]
    pub const fn active_count(&self) -> u32 {
        self.nz.count_ones()
    }

    pub fn from_trits(vals: &[i8; 64]) -> Result<Self, CoreError> {
        let mut nz = 0u64;
        let mut sign = 0u64;
        for (i, &v) in vals.iter().enumerate() {
            let bit = 1u64 << i;
            match v {
                0 => {}
                1 => {
                    nz |= bit;
                }
                -1 => {
                    nz |= bit;
                    sign |= bit;
                }
                other => return Err(CoreError::InvalidTritValue(other)),
            }
        }
        Ok(Self { nz, sign })
    }

    pub fn to_trits(&self) -> [Option<i8>; 64] {
        let mut out = [Some(0i8); 64];
        for (i, slot) in out.iter_mut().enumerate() {
            let bit = 1u64 << i;
            let is_nz = (self.nz & bit) != 0;
            let is_neg = (self.sign & bit) != 0;
            *slot = match (is_nz, is_neg) {
                (false, false) => Some(0),
                (true, false) => Some(1),
                (true, true) => Some(-1),
                (false, true) => None, // ControlTrap
            };
        }
        out
    }

    pub fn get(&self, idx: usize) -> Result<Trit, CoreError> {
        if idx >= 64 {
            return Err(CoreError::IndexOutOfBounds(idx));
        }
        let bit = 1u64 << idx;
        let is_nz = (self.nz & bit) != 0;
        let is_neg = (self.sign & bit) != 0;
        Ok(match (is_nz, is_neg) {
            (false, false) => Trit::Zero,
            (true, false) => Trit::PosOne,
            (true, true) => Trit::NegOne,
            (false, true) => Trit::ControlTrap,
        })
    }

    pub fn set(&mut self, idx: usize, val: Trit) -> Result<(), CoreError> {
        if idx >= 64 {
            return Err(CoreError::IndexOutOfBounds(idx));
        }
        let bit = 1u64 << idx;
        match val {
            Trit::Zero => {
                self.nz &= !bit;
                self.sign &= !bit;
            }
            Trit::PosOne => {
                self.nz |= bit;
                self.sign &= !bit;
            }
            Trit::NegOne => {
                self.nz |= bit;
                self.sign |= bit;
            }
            Trit::ControlTrap => {
                self.nz &= !bit;
                self.sign |= bit;
            }
        }
        Ok(())
    }

    #[inline]
    pub fn dot(&self, state: &Self) -> TdotResult {
        let (sum, zero_skipped, weight_trap) =
            tdot_zskip_64(self.nz, self.sign, state.nz, state.sign);
        TdotResult {
            sum,
            zero_skipped,
            trap: weight_trap || state.has_trap(),
        }
    }
}
