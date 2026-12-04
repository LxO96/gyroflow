// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright © 2026 Adrian <adrian.eddy at gmail>

//! LUTs shipped inside the binary, picked from the clip's recorded gamma so that turning
//! colour on for log footage lands on a viewable image without a trip to the file dialog.
//!
//! Matching is deliberately strict: a technical LUT is only correct for the exact
//! gamut/curve pair it was built for. S-Gamut3 and S-Gamut3.Cine share the S-Log3 curve but
//! not their primaries, so the .Cine LUT on plain S-Gamut3 would be quietly wrong. A clip
//! that matches nothing here gets no LUT, and the UI falls back to asking.

use super::{ parse_cube, Lut3D };

pub struct BuiltinLut {
    /// Shown in the panel and stored as `lut_name`. The project file also embeds the LUT data,
    /// so a project made with a built-in LUT reopens without needing a path.
    pub name: &'static str,
    cube: &'static str,
}

impl BuiltinLut {
    pub fn parse(&self) -> Option<Lut3D> { parse_cube(self.cube).ok() }
}

/// Sony's LC-709 Type A look: S-Log3/S-Gamut3.Cine to Rec.709, with the gentler,
/// Alexa-like contrast curve.
const SLOG3_SGAMUT3CINE_TO_LC709A: BuiltinLut = BuiltinLut {
    name: "SLog3SGamut3Cine_To_LC-709TypeA.cube",
    cube: include_str!("luts/SLog3SGamut3Cine_To_LC-709TypeA.cube"),
};

/// `gamma_equation` is the `"Gamma equation"` recording setting, e.g. `"S-Gamut3.Cine/S-Log3"`.
pub fn for_gamma_equation(gamma_equation: &str) -> Option<&'static BuiltinLut> {
    // Normalised so "S-Gamut3.Cine/S-Log3", "SGamut3Cine/SLog3" and casing variants agree.
    let norm: String = gamma_equation.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_ascii_lowercase();
    if norm.contains("slog3") && norm.contains("sgamut3cine") {
        return Some(&SLOG3_SGAMUT3CINE_TO_LC709A);
    }
    None
}

/// Whether the clip was recorded in S-Log3, whatever its gamut. The curve alone is what decides
/// how exposure has to be applied (`ColorAdjustments::source_slog3`), so unlike the LUT match
/// this does not care about primaries.
pub fn is_slog3(settings: &serde_json::Value) -> bool {
    settings.get("Gamma equation").and_then(|x| x.as_str()).map(|g| {
        g.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_ascii_lowercase().contains("slog3")
    }).unwrap_or(false)
}

/// Reads the gamma from a clip's `recording_settings` object.
pub fn for_recording_settings(settings: &serde_json::Value) -> Option<&'static BuiltinLut> {
    settings.get("Gamma equation").and_then(|x| x.as_str()).and_then(for_gamma_equation)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slog3_cine_matches_lc709_type_a() {
        let l = for_gamma_equation("S-Gamut3.Cine/S-Log3").expect("matched");
        assert_eq!(l.name, "SLog3SGamut3Cine_To_LC-709TypeA.cube");
        // The name has to keep the output-space guess working, or the export goes untagged.
        assert_eq!(crate::color::OutputColorSpace::from_lut_name(l.name), crate::color::OutputColorSpace::Rec709);
        let lut = l.parse().expect("bundled cube parses");
        assert_eq!(lut.size, 33);
    }

    #[test]
    fn matching_ignores_punctuation_and_case() {
        assert!(for_gamma_equation("sgamut3cine/slog3").is_some());
        assert!(for_gamma_equation("S-Log3 / S-Gamut3.Cine").is_some());
    }

    #[test]
    fn other_gammas_get_nothing() {
        // Same curve, different primaries: the .Cine LUT would be wrong here.
        assert!(for_gamma_equation("S-Gamut3/S-Log3").is_none());
        assert!(for_gamma_equation("S-Gamut/S-Log2").is_none());
        assert!(for_gamma_equation("HLG").is_none());
        assert!(for_gamma_equation("").is_none());
    }

    #[test]
    fn reads_from_recording_settings() {
        let s = serde_json::json!({ "Gamma equation": "S-Gamut3.Cine/S-Log3", "ISO": "800" });
        assert!(for_recording_settings(&s).is_some());
        assert!(for_recording_settings(&serde_json::json!({})).is_none());
        assert!(for_recording_settings(&serde_json::Value::Null).is_none());
    }

    #[test]
    fn slog3_is_detected_for_either_gamut() {
        assert!(is_slog3(&serde_json::json!({ "Gamma equation": "S-Gamut3.Cine/S-Log3" })));
        assert!(is_slog3(&serde_json::json!({ "Gamma equation": "S-Gamut3/S-Log3" })));
        assert!(!is_slog3(&serde_json::json!({ "Gamma equation": "S-Gamut/S-Log2" })));
        assert!(!is_slog3(&serde_json::json!({ "Gamma equation": "HLG" })));
        assert!(!is_slog3(&serde_json::Value::Null));
    }
}
