//! Furniture inside the existing door liners and seat envelopes. All dimensions
//! reference the same axle and road datum as the exterior.
use super::*;
use crate::mesh::{closed_lathe, rbox, rot_x};
use crate::parts::ax_to_mz;

pub(super) fn block(x: f64, y: f64, d: f64, half: [f64; 3], radius: f64, mat: Mat) -> Mesh {
    rbox(
        point(x, y, d),
        V::from_array(half) * 0.001,
        radius * 0.001,
        if radius < 10. { 1 } else { 2 },
        mat,
    )
}
fn dial(x: f64, y: f64, d: f64, r: f64) -> Mesh {
    let mut m = closed_lathe(
        &[(0., -6.), (r, -6.), (r, 0.), (0., 0.)],
        40,
        Mat::TrimBlack,
    );
    m.add(&closed_lathe(
        &[(r - 3., 0.), (r + 1., 0.), (r + 1., 2.), (r - 3., 2.)],
        40,
        Mat::Chrome,
    ));
    for p in &mut m.v {
        *p *= 0.001;
    }
    m.transform(Some(ax_to_mz()), point(x, y, d));
    m
}
fn instruments(parts: &mut Parts) {
    use Mat::*;
    let mut dash = Mesh::new();
    // Cowl, toe boards and the binnacle hood hide the supporting pressings
    // when viewed from eye height.
    dash.add(&block(
        0.,
        935.,
        330.,
        [733., 41., 155.],
        39.,
        InteriorPlastic,
    ));
    dash.add(&block(385., 950., 704., [160., 17., 55.], 16., TrimBlack));
    dash.add(&block(
        -375.,
        557.,
        596.,
        [276., 85., 78.],
        47.,
        InteriorPlastic,
    ));
    for x in [-605., -162., 162., 605.] {
        let h = 818.;
        dash.add(&block(x, h, 722., [51., 44., 9.], 9., MetalBare));
        dash.add(&block(x, h, 730., [47., 39., 7.], 7., TrimBlack));
        for j in 0..6 {
            dash.add(&block(
                x,
                h - 27. + 11. * j as f64,
                738.,
                [42., 1.8, 2.],
                1.5,
                InteriorPlastic,
            ));
        }
    }
    for x in [-370., 370.] {
        dash.add(&block(x, 760., 721., [290., 4., 6.], 3., Chrome));
        dash.add(&block(x, 749., 720., [290., 6., 6.], 4., TrimBlack));
    }
    dash.add(&block(-380., 643., 651., [220., 80., 8.], 8., TrimBlack));
    dash.add(&block(
        -380.,
        643.,
        658.,
        [216., 77., 7.],
        7.,
        InteriorPlastic,
    ));
    dash.add(&block(-380., 702., 666., [46., 6., 5.], 4., MetalBare));
    dash.add(&block(0., 793., 716., [119., 89., 16.], 13., TrimBlack));
    let mut display = block(0., 793., 732., [103., 67., 3.], 3., MetalBare);
    display.tint([0.045, 0.086, 0.134, 1.]);
    dash.add(&display);
    for (i, w) in [67., 35., 53., 42.].iter().enumerate() {
        let mut line = block(
            w - 85.,
            833. - i as f64 * 22.,
            736.,
            [*w, 1.6, 1.],
            1.,
            LampEmissive,
        );
        line.tint([0.23, 0.55, 0.84, 1.]);
        dash.add(&line);
    }
    dash.add(&block(
        0.,
        661.,
        709.,
        [117., 44., 12.],
        10.,
        InteriorPlastic,
    ));
    for x in [-72., 0., 72.] {
        dash.add(&dial(x, 661., 730., 29.));
    }
    dash.add(&block(385., 895., 725., [154., 60., 12.], 12., TrimBlack));
    for x in [324., 446.] {
        dash.add(&dial(x, 895., 743., 52.));
        for k in 0..13 {
            let a = (-120. + 20. * k as f64).to_radians();
            let mut tick = block(0., 0., 0., [1., 4., 1.], 0.9, LampEmissive);
            tick.transform(
                Some(crate::mesh::rot_z(-a)),
                point(x + 44. * a.sin(), 895. + 44. * a.cos(), 747.),
            );
            dash.add(&tick);
        }
        let mut needle = block(0., 0., 0., [19., 1.8, 1.], 1., LampEmissive);
        needle.tint([0.96, 0.06, 0.01, 1.]);
        needle.transform(Some(crate::mesh::rot_z(-0.4)), point(x - 17., 902., 748.));
        dash.add(&needle);
    }
    put(parts, "instrument_panel", dash);
    let mut console = block(0., 357., 1115., [133., 97., 481.], 42., InteriorPlastic);
    console.add(&block(0., 433., 1339., [125., 89., 221.], 40., TrimBlack));
    console.add(&block(
        0.,
        520.,
        1351.,
        [126., 37., 213.],
        30.,
        InteriorFabric,
    ));
    console.add(&block(0., 446., 893., [117., 12., 200.], 12., MetalBare));
    console.add(&block(0., 459., 893., [111., 8., 196.], 8., TrimBlack));
    console.add(&block(
        0.,
        474.,
        825.,
        [50., 12., 84.],
        12.,
        InteriorPlastic,
    ));
    console.add(&block(0., 507., 825., [9., 48., 9.], 8., Chrome));
    console.add(&block(0., 555., 825., [30., 30., 35.], 23., InteriorFabric));
    for x in [-53., 53.] {
        let mut holder = dial(x, 0., 0., 45.);
        holder.transform(
            Some(rot_x(std::f64::consts::FRAC_PI_2)),
            point(0., 470., 1013.),
        );
        console.add(&holder);
    }
    put(parts, "console", console);
    let mut carpet = block(0., 256., 1410., [687., 21., 921.], 20., InteriorFabric);
    for x in [-389., 389.] {
        carpet.add(&block(x, 279., 897., [212., 7., 260.], 7., TrimBlack));
    }
    carpet.add(&block(
        0.,
        410.,
        505.,
        [686., 24., 150.],
        23.,
        Mat::InteriorFabric,
    ));
    carpet.add(&block(
        0.,
        491.,
        490.,
        [681., 221., 32.],
        29.,
        Mat::InteriorFabric,
    ));
    carpet.add(&block(
        0.,
        419.,
        2335.,
        [685., 148., 36.],
        30.,
        Mat::InteriorFabric,
    ));
    put(parts, "carpet", carpet);
}
pub(super) fn draw(parts: &mut Parts) {
    instruments(parts);
    let mut mirror = block(0., 1201., 882., [118., 37., 14.], 12., Mat::TrimBlack);
    mirror.add(&block(0., 1201., 895., [111., 31., 3.], 3., Mat::Chrome));
    mirror.add(&block(
        0.,
        1245.,
        865.,
        [12., 53., 14.],
        10.,
        Mat::TrimBlack,
    ));
    put(parts, "rearview_mirror", mirror);
    for (key, m) in parts.iter_mut() {
        if key == "steering_wheel" {
            let mut hub = block(0., 0., 0., [83., 58., 29.], 28., Mat::TrimBlack);
            for s in [-1., 1.] {
                hub.add(&block(
                    105. * s,
                    4.,
                    -12.,
                    [55., 23., 13.],
                    11.,
                    Mat::InteriorPlastic,
                ));
                hub.add(&block(102. * s, 4., 2., [24., 19., 4.], 4., Mat::MetalBare));
                for y in [-6., 6.] {
                    hub.add(&block(
                        102. * s,
                        4. + y,
                        6.,
                        [19., 4., 2.],
                        2.,
                        Mat::TrimBlack,
                    ));
                }
            }
            hub.add(&block(
                0.,
                -96.,
                -10.,
                [21., 66., 11.],
                11.,
                Mat::InteriorPlastic,
            ));
            hub.add(&dial(0., 0., 32., 21.));
            hub.transform(Some(rot_x(20_f64.to_radians())), point(385., 830., 874.));
            m.add(&hub);
        } else if key.starts_with("seat_front_") {
            let x = if key.ends_with('L') { 385. } else { -385. };
            let mut insert = block(0., 0., 0., [144., 215., 15.], 14., Mat::InteriorFabric);
            for y in [-140., -70., 0., 70., 140.] {
                insert.add(&block(
                    0.,
                    y,
                    -12.,
                    [139., 32., 8.],
                    8.,
                    Mat::InteriorPlastic,
                ));
            }
            insert.transform(Some(rot_x(-0.23)), point(x, 674., 1394.));
            m.add(&insert);
            for s in [-1., 1.] {
                m.add(&block(
                    x + s * 186.,
                    433.,
                    1191.,
                    [48., 44., 199.],
                    41.,
                    Mat::InteriorFabric,
                ));
                m.add(&block(
                    x + s * 199.,
                    277.,
                    1205.,
                    [15., 27., 252.],
                    13.,
                    Mat::TrimBlack,
                ));
            }
            for d in [1050., 1120., 1190., 1260., 1330., 1400.] {
                m.add(&block(
                    x,
                    425.,
                    d,
                    [145., 17., 34.],
                    15.,
                    Mat::InteriorFabric,
                ));
            }
            // Taper the upper backrest and crown the head restraint.
            for p in &mut m.v {
                let u = ease((p.y - 0.73) / 0.32);
                p.x = mix(x * 0.001, p.x, 1. - 0.106 * u);
                p.z += 0.013 * ease((p.y - 1.09) / 0.15);
            }
        } else if key == "seat_rear" {
            for x in [-402., 0., 402.] {
                let mut insert = block(0., 0., 0., [157., 203., 26.], 26., Mat::InteriorFabric);
                for y in [-122., -61., 0., 61., 122.] {
                    insert.add(&block(
                        0.,
                        y,
                        -21.,
                        [139., 29., 10.],
                        10.,
                        Mat::InteriorPlastic,
                    ));
                }
                insert.transform(Some(rot_x(-0.29)), point(x, 749., 2347.));
                m.add(&insert);
                m.add(&block(
                    x,
                    476.,
                    2150.,
                    [155., 33., 197.],
                    32.,
                    Mat::InteriorFabric,
                ));
            }
        } else if key.starts_with("door_trim_") && key.len() == 12 {
            let s = if key.ends_with('L') { 1. } else { -1. };
            let rear = key.contains("_R");
            let x = if rear { 701. } else { 731. };
            let d = if rear { 2150. } else { 1060. };
            m.add(&block(
                s * x,
                729.,
                d,
                [22., 106., 390.],
                21.,
                Mat::InteriorFabric,
            ));
            m.add(&block(
                s * (x - 22.),
                799.,
                d,
                [5., 4., 379.],
                4.,
                Mat::MetalBare,
            ));
            m.add(&block(
                s * (x - 23.),
                721.,
                d - 176.,
                [8., 37., 86.],
                8.,
                Mat::TrimBlack,
            ));
            m.add(&block(
                s * (x - 36.),
                732.,
                d - 176.,
                [8., 8., 64.],
                7.,
                Mat::Chrome,
            ));
            m.add(&block(
                s * (x - 45.),
                586.,
                d,
                [42., 34., 290.],
                29.,
                Mat::InteriorPlastic,
            ));
            let mut speaker = dial(0., 0., 0., 78.);
            speaker.transform(
                Some(crate::mesh::rot_y(s * std::f64::consts::FRAC_PI_2)),
                point(s * (x - 37.), 432., d - 243.),
            );
            m.add(&speaker);
        }
    }
}
