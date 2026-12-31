//! Massless collision geometry from the same material coordinates as the skin.
//! Node and beam indices are in descriptor order, before adding wheels.
use super::{WeightedContact, WeightedVertex};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Laminate {
    /// Tempered door glazing replaces the aperture of its coarse frame.
    /// Old exports only carried laminated windscreens.
    #[serde(default)]
    pub tempered: bool,
    pub vertices: Vec<Binding>,
    pub faces: Vec<[u32; 3]>,
    pub beams: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Binding {
    pub weights: Vec<(u32, [f32; 3])>,
    pub offset: [f32; 3],
}

impl Laminate {
    pub(crate) fn compile(
        &self,
        desc: &crate::SoftVehicleDesc,
    ) -> Result<Arc<WeightedContact>, String> {
        let rest: Vec<_> = desc
            .nodes
            .iter()
            .map(|q| Vec3::from(q.position).as_dvec3())
            .collect();
        let mut vertices = Vec::with_capacity(self.vertices.len());
        for binding in &self.vertices {
            let mut w = Vec::new();
            for &(i, weight) in &binding.weights {
                if i as usize >= desc.nodes.len() {
                    return Err(format!("missing laminate node {i}"));
                }
                w.push((i as usize, Vec3::from(weight).as_dvec3()));
            }
            let v = WeightedVertex::new(w, Vec3::from(binding.offset).as_dvec3())
                .ok_or("invalid laminate weights")?;
            let [p, u, b] = v.basis(&rest);
            if !p.is_finite() || u.cross(b).try_normalize().is_none() {
                return Err("degenerate laminate material frame".into());
            }
            vertices.push(v);
        }
        if self.beams.iter().any(|&i| i >= desc.beams.len()) {
            return Err("missing laminate beam".into());
        }
        let faces = self.faces.iter().map(|t| t.map(|j| j as usize)).collect();
        let mut pane = WeightedContact::new(vertices, faces, self.beams.clone())
            .ok_or("invalid laminate topology")?;
        if self.tempered {
            pane.temper(
                self.beams
                    .iter()
                    .filter_map(|&i| desc.beams[i].jbeam.map(|j| j.deformation_trigger_ratio))
                    .fold(f32::INFINITY, f32::min),
            );
        }
        Ok(Arc::new(pane))
    }
}

#[test]
fn descriptor_roundtrip_and_invalid_supports() {
    use crate::{SoftBeam, SoftNode, SoftVehicleDesc};
    let panel = Laminate {
        tempered: false,
        vertices: (0..3)
            .map(|i| Binding {
                weights: (0..3)
                    .map(|j| {
                        (
                            j as u32,
                            [(i == j) as u8 as f32, [-1., 1., 0.][j], [-1., 0., 1.][j]],
                        )
                    })
                    .collect(),
                offset: [0., 0., 0.01],
            })
            .collect(),
        faces: vec![[0, 1, 2]],
        beams: vec![0],
    };
    let mut d = SoftVehicleDesc {
        nodes: [Vec3::ZERO, Vec3::X, Vec3::Y]
            .map(|p| SoftNode {
                position: p.to_array(),
                ..Default::default()
            })
            .to_vec(),
        beams: vec![SoftBeam {
            a: 0,
            b: 1,
            ..Default::default()
        }],
        laminates: vec![panel.clone()],
        ..Default::default()
    };
    let copy: SoftVehicleDesc = serde_json::from_slice(&serde_json::to_vec(&d).unwrap()).unwrap();
    assert_eq!(d.laminates, copy.laminates);
    assert!(copy.laminates[0].compile(&copy).is_ok());
    let mut bad = panel.clone();
    bad.vertices[0].weights[0].1[0] = 0.;
    assert!(bad.compile(&d).is_err());
    let mut bad = panel.clone();
    bad.faces[0][2] = 3;
    assert!(bad.compile(&d).is_err());
    d.beams.clear();
    assert!(panel.compile(&d).is_err());
    d.beams = copy.beams;
    d.nodes[2].position = [2., 0., 0.];
    assert!(panel.compile(&d).is_err());
    d.nodes.pop();
    assert!(panel.compile(&d).is_err());
}
