use serde::{Deserialize, Serialize};

/// Semantic hub category encoded in bits 32..48 of [`HubHandle`].
#[repr(u16)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum HubType {
    Unknown = 0,
    DenseTernary = 1,
    EpitaxialAdapter = 2,
    ShuntBypass = 3,
    IdentityAnchor = 4,
    VisionPatchEncoder = 5,
    Custom = 0xFFFF,
}

impl HubType {
    pub fn from_u16(raw: u16) -> Self {
        match raw {
            0 => Self::Unknown,
            1 => Self::DenseTernary,
            2 => Self::EpitaxialAdapter,
            3 => Self::ShuntBypass,
            4 => Self::IdentityAnchor,
            5 => Self::VisionPatchEncoder,
            _ => Self::Custom,
        }
    }
}

/// Generational 64-bit hub handle replacing raw inter-hub pointers.
///
/// Bit layout:
/// - `[63..48]`: 16-bit `EpochID`
/// - `[47..32]`: 16-bit `HubType`
/// - `[31..0]`:  32-bit `ArenaOffset` (byte offset into the epoch arena)
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct HubHandle(u64);

impl HubHandle {
    #[inline]
    pub const fn new(epoch_id: u16, hub_type: u16, arena_offset: u32) -> Self {
        let raw = ((epoch_id as u64) << 48)
            | (((hub_type as u64) & 0xFFFF) << 32)
            | (arena_offset as u64);
        Self(raw)
    }

    #[inline]
    pub const fn from_typed(epoch_id: u16, hub_type: HubType, arena_offset: u32) -> Self {
        Self::new(epoch_id, hub_type as u16, arena_offset)
    }

    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn epoch_id(self) -> u16 {
        (self.0 >> 48) as u16
    }

    #[inline]
    pub const fn hub_type_raw(self) -> u16 {
        ((self.0 >> 32) & 0xFFFF) as u16
    }

    #[inline]
    pub fn hub_type(self) -> HubType {
        HubType::from_u16(self.hub_type_raw())
    }

    #[inline]
    pub const fn arena_offset(self) -> u32 {
        (self.0 & 0xFFFF_FFFF) as u32
    }
}
