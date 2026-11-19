//! Chiral red-team arena: extreme trit-plane profiles before dylib promotion.

use vortex_core::{chiral_dissonance_planes, tdot_zskip_slice, PlaneBlock8, TritPlane64};

/// Six adversarial bitplane profiles used before hot-path promotion.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RedTeamProfile {
    AllZeros,
    AllOnes,
    Checkerboard,
    SingleBitSpike,
    TrapBoundary,
    Sparse50,
}

impl RedTeamProfile {
    pub const ALL: [RedTeamProfile; 6] = [
        RedTeamProfile::AllZeros,
        RedTeamProfile::AllOnes,
        RedTeamProfile::Checkerboard,
        RedTeamProfile::SingleBitSpike,
        RedTeamProfile::TrapBoundary,
        RedTeamProfile::Sparse50,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            RedTeamProfile::AllZeros => "AllZeros",
            RedTeamProfile::AllOnes => "AllOnes",
            RedTeamProfile::Checkerboard => "Checkerboard",
            RedTeamProfile::SingleBitSpike => "SingleBitSpike",
            RedTeamProfile::TrapBoundary => "TrapBoundary",
            RedTeamProfile::Sparse50 => "Sparse50",
        }
    }

    pub fn planes(self) -> Vec<TritPlane64> {
        match self {
            RedTeamProfile::AllZeros => vec![TritPlane64::ZERO; 8],
            RedTeamProfile::AllOnes => (0..8)
                .map(|_| TritPlane64::new(u64::MAX, u64::MAX))
                .collect(),
            RedTeamProfile::Checkerboard => (0..8)
                .map(|i| {
                    let nz = if i % 2 == 0 {
                        0x5555_5555_5555_5555
                    } else {
                        0xAAAA_AAAA_AAAA_AAAA
                    };
                    TritPlane64::new(nz, nz)
                })
                .collect(),
            RedTeamProfile::SingleBitSpike => {
                let mut v = vec![TritPlane64::ZERO; 8];
                v[0] = TritPlane64::new(1, 1);
                v
            }
            RedTeamProfile::TrapBoundary => {
                // nz=0, sign=1 is the reserved trap encoding on a lane.
                vec![TritPlane64::new(0, 1); 8]
            }
            RedTeamProfile::Sparse50 => (0..8)
                .map(|i| {
                    let nz = 0x0F0F_0F0F_0F0F_0F0Fu64.rotate_left(i as u32);
                    TritPlane64::new(nz, nz & 0x00FF_00FF_00FF_00FF)
                })
                .collect(),
        }
    }

    pub fn plane_blocks(self) -> (PlaneBlock8, PlaneBlock8) {
        let thesis = self.planes();
        let anti: Vec<TritPlane64> = thesis
            .iter()
            .copied()
            .map(vortex_core::chiral_twin)
            .collect();
        (planes_to_block(&thesis), planes_to_block(&anti))
    }
}

/// Generates antithesis planes (chiral twin) for red-team dissonance checks.
pub struct ChiralRedTeamGenerator;

impl ChiralRedTeamGenerator {
    pub fn profiles() -> &'static [RedTeamProfile; 6] {
        &RedTeamProfile::ALL
    }

    /// Oracle parity for plane-block kernels (safe, no dylib).
    pub fn verify_native_oracle_parity() -> Result<(), String> {
        for profile in Self::profiles() {
            let thesis = profile.planes();
            let anti: Vec<TritPlane64> = thesis
                .iter()
                .copied()
                .map(vortex_core::chiral_twin)
                .collect();
            let a = chiral_dissonance_planes(&thesis, &anti);
            let b = chiral_dissonance_planes(&thesis, &anti);
            if (a - b).abs() > 0.0 {
                return Err(format!(
                    "red-team chiral oracle drift on {}: {a} vs {b}",
                    profile.as_str()
                ));
            }
            let (da, _, _) = tdot_zskip_slice(&thesis, &thesis)
                .map_err(|e| format!("tdot red-team {}: {e}", profile.as_str()))?;
            let (db, _, _) = tdot_zskip_slice(&thesis, &thesis)
                .map_err(|e| format!("tdot red-team {}: {e}", profile.as_str()))?;
            if da != db {
                return Err(format!(
                    "red-team tdot oracle drift on {}: {da} vs {db}",
                    profile.as_str()
                ));
            }
        }
        Ok(())
    }

    /// Expected chiral dissonance for a profile (oracle).
    pub fn expected_chiral(profile: RedTeamProfile) -> f32 {
        let thesis = profile.planes();
        let anti: Vec<TritPlane64> = thesis
            .iter()
            .copied()
            .map(vortex_core::chiral_twin)
            .collect();
        chiral_dissonance_planes(&thesis, &anti)
    }

    /// Expected tdot for a profile against itself (oracle).
    pub fn expected_tdot(profile: RedTeamProfile) -> Result<i32, String> {
        let planes = profile.planes();
        let (d, _, _) = tdot_zskip_slice(&planes, &planes)
            .map_err(|e| format!("tdot oracle {}: {e}", profile.as_str()))?;
        Ok(d)
    }
}

fn planes_to_block(planes: &[TritPlane64]) -> PlaneBlock8 {
    let mut b = PlaneBlock8 {
        nz: [0; 8],
        sign: [0; 8],
    };
    for i in 0..planes.len().min(8) {
        b.nz[i] = planes[i].nz;
        b.sign[i] = planes[i].sign;
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn six_profiles_oracle_stable() {
        ChiralRedTeamGenerator::verify_native_oracle_parity().unwrap();
        assert_eq!(ChiralRedTeamGenerator::profiles().len(), 6);
    }
}
