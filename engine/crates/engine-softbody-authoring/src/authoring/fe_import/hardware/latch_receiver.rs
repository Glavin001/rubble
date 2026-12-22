//! A fitted hood can latch to a bolted radiator module. The regular
//! closure search sees the hinges on the body but misses this joint,
//! leaving a fallback latch on the distant rail instead. Recover the
//! actual receiver after placement, without moving either group's nodes.
use super::{latch, nearest_fe, Classification, Host, Kind, Site, SiteKind, Summary};
use glam::DVec3;

pub(in super::super) fn resolve(
    s: &Summary,
    cls: &Classification,
    sites: &mut [Site],
) -> Result<(), String> {
    if std::env::var("FE_FITTED_LATCH").as_deref() != Ok("1") {
        return Ok(());
    }
    if !latch::enabled() || !super::super::kit_car::contact_skin::fit::enabled(s) {
        return Err(
            "FE_FITTED_LATCH requires FE_FITTED_CONTACT, a fitted unibody and FE_LOCAL_HOOD_LATCH"
                .into(),
        );
    }
    recover(s, cls, sites)
}

fn recover(s: &Summary, cls: &Classification, sites: &mut [Site]) -> Result<(), String> {
    let site = sites
        .iter_mut()
        .find(|v| v.kind == SiteKind::Latch && cls.groups[v.g].kind == Kind::Hood && !v.from_fe)
        .ok_or("No unresolved fitted hood latch")?;
    let mut source = None;
    for join in &s.model.joins {
        if join.kind != "extra_nodes" {
            continue;
        }
        for (a, b) in [(join.a, join.b), (join.b, join.a)] {
            let (Some(&ia), Some(&ib)) = (s.part_index.get(&a), s.part_index.get(&b)) else {
                continue;
            };
            let (Host::Group(ga), Host::Group(gb)) = (cls.host[ia], cls.host[ib]) else {
                continue;
            };
            if ga != site.g
                || cls.groups[gb].kind != Kind::Bumper
                || cls.groups[gb].name != "bumper_beam_F"
                || !s.model.parts[ib].name.starts_with("radiator_support_")
            {
                continue;
            }
            let [at] = join.points_m.as_slice() else {
                return Err("Expected one hood latch point".into());
            };
            let receiver = nearest_fe(s, &[ib], DVec3::from_array(*at));
            if receiver == DVec3::from_array(*at)
                || !latch::local(receiver, DVec3::from_array(*at))
                || source.replace((gb, *at, receiver)).is_some()
            {
                return Err("Ambiguous or distant radiator latch receiver".into());
            }
        }
    }
    let (to, at, receiver) = source.ok_or("Missing hood-to-radiator latch join")?;
    site.to = to;
    site.at = at;
    site.to_at = receiver.to_array();
    site.from_fe = true;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "KIT_FIT_SUMMARY=/absolute/path/to/compact/summary"]
    fn only_a_unique_explicit_radiator_join_can_replace_a_fallback_latch() {
        use super::super::super::{classify, kit_car};
        let root = std::env::var("KIT_FIT_SUMMARY").expect("set KIT_FIT_SUMMARY");
        let mut s = Summary::load(std::path::Path::new(&root)).unwrap();
        s.model.name = "kit_fit".into();
        let cls = classify::classify(&s, &kit_car::hints(&s)).unwrap();
        let mut sites = super::super::sites(&s, &cls);
        let i = sites
            .iter()
            .position(|v| v.kind == SiteKind::Latch && cls.groups[v.g].kind == Kind::Hood)
            .unwrap();
        assert!(!sites[i].from_fe);
        let original = sites.clone();
        recover(&s, &cls, &mut sites).unwrap();
        let v = &sites[i];
        assert!(v.from_fe && v.to != original[i].to);
        assert_eq!(cls.groups[v.to].name, "bumper_beam_F");
        let span = DVec3::from_array(v.at).distance(DVec3::from_array(v.to_at));
        assert!(span > 0.0 && span < 0.15);
        let source = s
            .model
            .joins
            .iter()
            .position(|j| j.kind == "extra_nodes" && j.points_m == [v.at])
            .unwrap();
        assert!(recover(&s, &cls, &mut sites).is_err());
        let mut sites = original;
        let join = s.model.joins.remove(source);
        assert!(recover(&s, &cls, &mut sites).is_err());
        s.model.joins.extend([join.clone(), join]);
        assert!(recover(&s, &cls, &mut sites).is_err());
        assert!(!sites[i].from_fe);
    }
}
