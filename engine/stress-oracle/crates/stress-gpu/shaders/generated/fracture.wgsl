struct FractureParams_std140_0
{
    @align(16) chunk_count_0 : u32,
    @align(4) bond_count_0 : u32,
    @align(8) body_count_0 : u32,
    @align(4) max_bodies_0 : u32,
    @align(16) step_0 : u32,
    @align(4) pool_cap_0 : u32,
    @align(8) impact_peak_0 : u32,
    @align(4) parity_0 : u32,
    @align(16) dt_0 : f32,
    @align(4) band_0 : f32,
    @align(8) scale_m_0 : f32,
    @align(4) scale_s_0 : f32,
    @align(16) scale_j_0 : f32,
    @align(4) strike_speed_0 : f32,
    @align(8) shot_count_0 : u32,
    @align(4) chunk_used_0 : u32,
    @align(16) bond_used_0 : u32,
    @align(4) ev_broken_cap_0 : u32,
    @align(8) ev_moved_cap_0 : u32,
    @align(4) ev_frames_cap_0 : u32,
    @align(16) load_model_0 : u32,
    @align(4) strike_model_0 : u32,
    @align(8) fracture_work_0 : u32,
    @align(4) sweeps_0 : u32,
    @align(16) gx_0 : f32,
    @align(4) gy_0 : f32,
    @align(8) gz_0 : f32,
    @align(4) lp_c1_0 : f32,
    @align(16) lp_c2_0 : f32,
    @align(4) ext_chunks_0 : u32,
    @align(8) ext_adj_0 : u32,
    @align(4) ext_mat_0 : u32,
    @align(16) lp_scale_0 : f32,
    @align(4) cs_sweeps_0 : u32,
    @align(8) cs_row_cap_0 : u32,
    @align(4) cs_c1_0 : f32,
    @align(16) cs_c2_0 : f32,
    @align(4) cs_row_offset_0 : u32,
    @align(8) ext_sides_0 : u32,
    @align(4) strike_radius_0 : f32,
    @align(16) gi_mode_0 : u32,
    @align(4) gi_scale_0 : f32,
    @align(8) gi_sweeps_0 : u32,
    @align(4) gi_pad_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : FractureParams_std140_0;
@binding(5) @group(0) var<storage, read_write> atom_0 : array<atomic<u32>>;

@binding(4) @group(0) var<storage, read_write> work_0 : array<u32>;

@binding(11) @group(0) var<storage, read> sort_0 : array<u32>;

@binding(12) @group(0) var<storage, read_write> loads_0 : array<vec4<f32>>;

@binding(6) @group(0) var<storage, read_write> frames_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read_write> bodies_0 : array<vec4<f32>>;

@binding(1) @group(0) var<storage, read> chunks_0 : array<vec4<f32>>;

struct Record_std430_0
{
    @align(16) ids_0 : vec4<u32>,
    @align(16) point_0 : vec4<f32>,
    @align(16) impulse_0 : vec4<f32>,
    @align(16) other_0 : vec4<f32>,
    @align(16) key_0 : vec4<u32>,
};

@binding(10) @group(0) var<storage, read> manifolds_0 : array<Record_std430_0>;

@binding(2) @group(0) var<storage, read> bonds_0 : array<vec4<u32>>;

@binding(13) @group(0) var<storage, read_write> args_0 : array<u32>;

@binding(15) @group(0) var<storage, read> info_0 : array<u32>;

struct ScanParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) in_base_0 : u32,
    @align(8) out_base_0 : u32,
    @align(4) block_base_0 : u32,
};

@binding(14) @group(0) var<uniform> scan_0 : ScanParams_std140_0;
@binding(3) @group(0) var<storage, read> parts_0 : array<vec4<f32>>;

@binding(8) @group(0) var<storage, read_write> colliders_0 : array<vec4<f32>>;

@binding(9) @group(0) var<storage, read_write> collider_info_0 : array<vec4<u32>>;

@binding(17) @group(0) var<storage, read> view_chunks_0 : array<vec4<f32>>;

struct ViewParams_std140_0
{
    @align(16) mode_0 : u32,
    @align(4) shot_count_1 : u32,
    @align(8) impactor_base_0 : u32,
    @align(4) pad0_0 : u32,
    @align(16) rest_speed_0 : f32,
    @align(4) pad1_0 : f32,
    @align(8) pad2_0 : f32,
    @align(4) pad3_0 : f32,
};

@binding(16) @group(0) var<uniform> view_0 : ViewParams_std140_0;
@binding(18) @group(0) var<storage, read_write> objects_0 : array<vec4<f32>>;

@binding(20) @group(0) var<storage, read> shot_bodies_0 : array<u32>;

@binding(19) @group(0) var<storage, read_write> lines_0 : array<f32>;

@binding(21) @group(0) var<storage, read> geometry_0 : array<vec4<f32>>;

@binding(22) @group(0) var<storage, read> shots_0 : array<vec4<f32>>;

@binding(24) @group(0) var<storage, read_write> lp_0 : array<vec4<f32>>;

@binding(23) @group(0) var<storage, read> ext_0 : array<vec4<f32>>;

@binding(25) @group(0) var<storage, read_write> engine_contacts_0 : array<vec4<f32>>;

struct CrushParams_std140_0
{
    @align(16) enabled_0 : u32,
    @align(4) mode_1 : u32,
    @align(8) fragments_0 : u32,
    @align(4) pool_size_0 : u32,
    @align(16) max_events_0 : u32,
    @align(4) t_bonds_0 : u32,
    @align(8) t_adj_0 : u32,
    @align(4) t_list_0 : u32,
    @align(16) t_pool_0 : u32,
    @align(4) r_bill_0 : u32,
    @align(8) r_shot_0 : u32,
    @align(4) r_events_0 : u32,
    @align(16) park_y_0 : f32,
    @align(4) park_step_0 : f32,
    @align(8) flow_0 : u32,
    @align(4) t_normal_0 : u32,
    @align(16) r_flow_0 : u32,
    @align(4) r_blast_0 : u32,
    @align(8) particle_ccd_0 : u32,
    @align(4) r_virial_0 : u32,
    @align(16) bond_virial_0 : u32,
    @align(4) pad1_1 : f32,
};

@binding(28) @group(0) var<uniform> crush_0 : CrushParams_std140_0;
@binding(27) @group(0) var<storage, read_write> crush_rw_0 : array<vec4<f32>>;

@binding(26) @group(0) var<storage, read> crush_tab_0 : array<vec4<f32>>;

fn lp_body_0( b_0 : u32) -> u32
{
    return u32(22) * params_0.chunk_count_0 + u32(7) * b_0;
}

fn il_t_in_0( b_1 : u32) -> f32
{
    return lp_0[lp_body_0(b_1) + u32(5)].w;
}

fn a_sums_0() -> u32
{
    return u32(3) * params_0.chunk_count_0;
}

fn a_dirty_0() -> u32
{
    return a_sums_0() + u32(20) * params_0.chunk_count_0;
}

fn a_best_count_0() -> u32
{
    return a_dirty_0() + params_0.body_count_0;
}

fn a_best_root_0() -> u32
{
    return a_best_count_0() + params_0.body_count_0;
}

fn a_counters_0() -> u32
{
    return a_best_root_0() + params_0.body_count_0;
}

fn a_strike_0() -> u32
{
    return a_counters_0() + u32(26);
}

fn il_t_in_1( b_2 : u32) -> f32
{
    var _S1 : u32 = atomicLoad(&(atom_0[a_strike_0() + u32(9) * b_2 + u32(6)]));
    return (bitcast<f32>((_S1)));
}

fn w_body_0() -> u32
{
    return u32(0);
}

fn body_of_0( c_0 : u32) -> u32
{
    return work_0[w_body_0() + c_0];
}

fn a_first_0( shot_0 : u32) -> u32
{
    return a_strike_0() + u32(29) * params_0.body_count_0 + shot_0;
}

fn a_il_cursor_0() -> u32
{
    return a_first_0(u32(0)) + u32(1024);
}

fn a_cs_0( b_3 : u32) -> u32
{
    return a_il_cursor_0() + u32(1) + u32(12) * b_3;
}

fn cs_struck_0( b_4 : u32) -> bool
{
    var _S2 : bool;
    if(b_4 < (params_0.body_count_0))
    {
        var _S3 : u32 = atomicLoad(&(atom_0[a_cs_0(b_4) + u32(1)]));
        _S2 = _S3 != u32(0);
    }
    else
    {
        _S2 = false;
    }
    return _S2;
}

fn il_struck_0( b_5 : u32) -> bool
{
    var _S4 : bool = cs_struck_0(b_5);
    return _S4;
}

fn il_path_0( b_6 : u32,  contact_0 : ptr<function, vec3<f32>>,  d_0 : ptr<function, vec3<f32>>,  speed_0 : ptr<function, f32>)
{
    var _S5 : u32 = lp_body_0(b_6);
    (*contact_0) = lp_0[_S5 + u32(2)].xyz;
    var r1_0 : vec4<f32> = lp_0[_S5 + u32(3)];
    (*d_0) = lp_0[_S5 + u32(3)].xyz;
    (*speed_0) = r1_0.w;
    return;
}

struct IlStriker_0
{
     body_0 : u32,
     bound_0 : f32,
     radius_0 : f32,
     mass_0 : f32,
     m_eff_0 : f32,
     modulus_0 : f32,
     launch_0 : u32,
};

fn il_striker_0( b_7 : u32) -> IlStriker_0
{
    var _S6 : u32 = lp_body_0(b_7);
    var s_0 : IlStriker_0;
    s_0.body_0 = (bitcast<u32>((lp_0[_S6 + u32(4)].w)));
    var _S7 : f32 = lp_0[_S6 + u32(4)].y;
    s_0.bound_0 = 1.00999999046325684f * _S7 + 0.00100000004749745f;
    s_0.radius_0 = _S7;
    s_0.mass_0 = lp_0[_S6 + u32(5)].z;
    s_0.m_eff_0 = lp_0[_S6 + u32(4)].x;
    s_0.modulus_0 = lp_0[_S6 + u32(4)].z;
    s_0.launch_0 = (bitcast<u32>((lp_0[_S6 + u32(6)].y)));
    return s_0;
}

struct Quat_0
{
     w_0 : f32,
     x_0 : f32,
     y_0 : f32,
     z_0 : f32,
};

fn quat_of_0( q_0 : vec4<f32>) -> Quat_0
{
    var r_0 : Quat_0;
    r_0.x_0 = q_0.x;
    r_0.y_0 = q_0.y;
    r_0.z_0 = q_0.z;
    r_0.w_0 = q_0.w;
    return r_0;
}

fn conj_0( q_1 : Quat_0) -> Quat_0
{
    var c_1 : Quat_0;
    c_1.w_0 = q_1.w_0;
    c_1.x_0 = - q_1.x_0;
    c_1.y_0 = - q_1.y_0;
    c_1.z_0 = - q_1.z_0;
    return c_1;
}

fn quat_mul_0( a_0 : Quat_0,  o_0 : Quat_0) -> Quat_0
{
    var r_1 : Quat_0;
    r_1.w_0 = a_0.w_0 * o_0.w_0 - a_0.x_0 * o_0.x_0 - a_0.y_0 * o_0.y_0 - a_0.z_0 * o_0.z_0;
    r_1.x_0 = a_0.w_0 * o_0.x_0 + a_0.x_0 * o_0.w_0 + a_0.y_0 * o_0.z_0 - a_0.z_0 * o_0.y_0;
    r_1.y_0 = a_0.w_0 * o_0.y_0 - a_0.x_0 * o_0.z_0 + a_0.y_0 * o_0.w_0 + a_0.z_0 * o_0.x_0;
    r_1.z_0 = a_0.w_0 * o_0.z_0 + a_0.x_0 * o_0.y_0 - a_0.y_0 * o_0.x_0 + a_0.z_0 * o_0.w_0;
    return r_1;
}

fn normalized_0( q_2 : Quat_0) -> Quat_0
{
    var _S8 : f32 = q_2.w_0;
    var _S9 : f32 = q_2.x_0;
    var _S10 : f32 = q_2.y_0;
    var _S11 : f32 = q_2.z_0;
    var n_1 : f32 = sqrt(_S8 * _S8 + _S9 * _S9 + _S10 * _S10 + _S11 * _S11);
    var r_2 : Quat_0;
    r_2.w_0 = q_2.w_0 / n_1;
    r_2.x_0 = q_2.x_0 / n_1;
    r_2.y_0 = q_2.y_0 / n_1;
    r_2.z_0 = q_2.z_0 / n_1;
    return r_2;
}

fn rot_from_rubble_0( q_3 : Quat_0) -> Quat_0
{
    var axes_0 : Quat_0;
    axes_0.w_0 = 0.70710676908493042f;
    axes_0.x_0 = 0.70710676908493042f;
    axes_0.y_0 = 0.0f;
    axes_0.z_0 = 0.0f;
    return normalized_0(quat_mul_0(axes_0, q_3));
}

fn from_rubble_0( v_0 : vec3<f32>) -> vec3<f32>
{
    return vec3<f32>(v_0.x, - v_0.z, v_0.y);
}

fn rotate_0( q_4 : Quat_0,  v_1 : vec3<f32>) -> vec3<f32>
{
    var qv_0 : vec3<f32> = vec3<f32>(q_4.x_0, q_4.y_0, q_4.z_0);
    var t_0 : vec3<f32> = cross(qv_0, v_1) * vec3<f32>(2.0f);
    return v_1 + t_0 * vec3<f32>(q_4.w_0) + cross(qv_0, t_0);
}

fn structure_pose_0( slot_0 : u32,  b_8 : u32,  q_5 : ptr<function, Quat_0>,  origin_0 : ptr<function, vec3<f32>>)
{
    var _S12 : u32 = u32(2) * slot_0;
    var com_0 : vec3<f32> = frames_0[_S12].xyz;
    var _S13 : Quat_0 = normalized_0(quat_mul_0(rot_from_rubble_0(quat_of_0(bodies_0[b_8 + u32(1)])), conj_0(quat_of_0(frames_0[_S12 + u32(1)]))));
    (*q_5) = _S13;
    (*origin_0) = from_rubble_0(bodies_0[b_8].xyz) - rotate_0(_S13, com_0);
    return;
}

fn chunk_box_world_0( k_0 : u32,  q_6 : ptr<function, Quat_0>) -> vec3<f32>
{
    var slot_1 : u32 = body_of_0(k_0);
    var origin_1 : vec3<f32>;
    structure_pose_0(slot_1, u32(7) * slot_1, &((*q_6)), &(origin_1));
    return origin_1 + rotate_0((*q_6), geometry_0[u32(3) * k_0].xyz);
}

fn float_bits_0( bits_0 : u32) -> f32
{
    return (bitcast<f32>((bits_0)));
}

fn il_interval_0( k_1 : u32,  p_0 : vec3<f32>,  d_1 : vec3<f32>,  pad_0 : f32) -> vec2<f32>
{
    var q_7 : Quat_0;
    var _S14 : vec3<f32> = chunk_box_world_0(k_1, &(q_7));
    var _S15 : u32 = u32(3) * k_1;
    var _S16 : Quat_0 = normalized_0(quat_mul_0(q_7, quat_of_0(geometry_0[_S15 + u32(2)])));
    var _S17 : vec3<f32> = geometry_0[_S15 + u32(1)].xyz;
    var inf_0 : f32 = float_bits_0(u32(2139095040));
    var t0_0 : f32 = - inf_0;
    var t1_0 : f32 = inf_0;
    var ax_0 : u32 = u32(0);
    loop
    {
        if(ax_0 < u32(3))
        {
        }
        else
        {
            break;
        }
        var e_0 : vec3<f32> = vec3<f32>(0.0f);
        e_0[ax_0] = 1.0f;
        var axis_0 : vec3<f32> = rotate_0(_S16, e_0);
        var o_1 : f32 = dot(p_0 - _S14, axis_0);
        var dv_0 : f32 = dot(d_1, axis_0);
        var ext_1 : f32 = _S17[ax_0] + pad_0;
        if((abs(dv_0)) < 9.99999971718068537e-10f)
        {
            if((abs(o_1)) > ext_1)
            {
                return vec2<f32>(1.0f, 0.0f);
            }
            ax_0 = ax_0 + u32(1);
            continue;
        }
        var ta_0 : f32 = (- ext_1 - o_1) / dv_0;
        var tb_0 : f32 = (ext_1 - o_1) / dv_0;
        var _S18 : f32 = min(t1_0, max(ta_0, tb_0));
        t0_0 = max(t0_0, min(ta_0, tb_0));
        t1_0 = _S18;
        ax_0 = ax_0 + u32(1);
    }
    return vec2<f32>(t0_0, t1_0);
}

fn a_il_0( b_9 : u32) -> u32
{
    return a_strike_0() + u32(23) * params_0.body_count_0 + u32(6) * b_9;
}

fn il_tube_0( k_2 : u32,  b_10 : ptr<function, u32>,  t_1 : ptr<function, vec2<f32>>) -> bool
{
    (*b_10) = u32(0);
    (*t_1) = vec2<f32>(1.0f, 0.0f);
    if(k_2 >= (params_0.chunk_count_0))
    {
        return false;
    }
    var _S19 : u32 = body_of_0(k_2);
    (*b_10) = _S19;
    var _S20 : bool = il_struck_0(_S19);
    if(!_S20)
    {
        return false;
    }
    var contact_1 : vec3<f32>;
    var d_2 : vec3<f32>;
    var speed_1 : f32;
    il_path_0((*b_10), &(contact_1), &(d_2), &(speed_1));
    var _S21 : vec2<f32> = il_interval_0(k_2, contact_1, d_2, il_striker_0((*b_10)).radius_0);
    (*t_1) = _S21;
    var _S22 : bool;
    if((_S21.x) <= (_S21.y))
    {
        var _S23 : f32 = (*t_1).y;
        var _S24 : u32 = atomicLoad(&(atom_0[a_il_0((*b_10))]));
        _S22 = _S23 > (bitcast<f32>((_S24)));
    }
    else
    {
        _S22 = false;
    }
    return _S22;
}

fn strike_at_0( b_11 : u32) -> u32
{
    return u32(2) * params_0.body_count_0 + u32(9) * params_0.chunk_count_0 + u32(3) * b_11;
}

fn struck_0( b_12 : u32,  shot_1 : ptr<function, u32>) -> bool
{
    var k_3 : u32 = u32(frames_0[strike_at_0(b_12)].w);
    (*shot_1) = k_3 - u32(1);
    return k_3 != u32(0);
}

fn il_struck_1( b_13 : u32) -> bool
{
    var shot_2 : u32;
    var _S25 : bool;
    if((params_0.shot_count_0) > u32(0))
    {
        _S25 = b_13 < (params_0.body_count_0);
    }
    else
    {
        _S25 = false;
    }
    if(_S25)
    {
        _S25 = struck_0(b_13, &(shot_2));
    }
    else
    {
        _S25 = false;
    }
    return _S25;
}

fn il_path_1( b_14 : u32,  contact_2 : ptr<function, vec3<f32>>,  d_3 : ptr<function, vec3<f32>>,  speed_2 : ptr<function, f32>)
{
    var st_0 : u32 = strike_at_0(b_14);
    var rel_0 : vec3<f32> = frames_0[st_0 + u32(1)].xyz;
    var _S26 : f32 = length(rel_0);
    (*speed_2) = _S26;
    (*d_3) = rel_0 / vec3<f32>(max(_S26, 9.999999960041972e-13f));
    (*contact_2) = frames_0[st_0 + u32(2)].xyz;
    return;
}

fn il_striker_1( b_15 : u32) -> IlStriker_0
{
    var _S27 : u32 = u32(5) * (u32(frames_0[strike_at_0(b_15)].w) - u32(1));
    var info_1 : vec4<f32> = shots_0[_S27];
    var s_1 : IlStriker_0;
    s_1.body_0 = (bitcast<u32>((info_1.x)));
    s_1.bound_0 = info_1.y;
    s_1.radius_0 = info_1.z;
    s_1.mass_0 = info_1.w;
    var inv_mass_0 : f32 = bodies_0[u32(7) * b_15].w;
    var _S28 : f32;
    if(inv_mass_0 == 0.0f)
    {
        _S28 = s_1.mass_0;
    }
    else
    {
        _S28 = s_1.mass_0 / (1.0f + s_1.mass_0 * inv_mass_0);
    }
    s_1.m_eff_0 = _S28;
    var _S29 : u32 = _S27 + u32(1);
    s_1.modulus_0 = shots_0[_S29].x;
    s_1.launch_0 = (bitcast<u32>((shots_0[_S29].y)));
    return s_1;
}

fn il_tube_1( k_4 : u32,  b_16 : ptr<function, u32>,  t_2 : ptr<function, vec2<f32>>) -> bool
{
    (*b_16) = u32(0);
    (*t_2) = vec2<f32>(1.0f, 0.0f);
    if(k_4 >= (params_0.chunk_count_0))
    {
        return false;
    }
    var _S30 : u32 = body_of_0(k_4);
    (*b_16) = _S30;
    if(!il_struck_1(_S30))
    {
        return false;
    }
    var contact_3 : vec3<f32>;
    var d_4 : vec3<f32>;
    var speed_3 : f32;
    il_path_1((*b_16), &(contact_3), &(d_4), &(speed_3));
    var _S31 : vec2<f32> = il_interval_0(k_4, contact_3, d_4, il_striker_1((*b_16)).radius_0);
    (*t_2) = _S31;
    var _S32 : bool;
    if((_S31.x) <= (_S31.y))
    {
        var _S33 : f32 = (*t_2).y;
        var _S34 : u32 = atomicLoad(&(atom_0[a_il_0((*b_16))]));
        _S32 = _S33 > (bitcast<f32>((_S34)));
    }
    else
    {
        _S32 = false;
    }
    return _S32;
}

fn il_entry_0( b_17 : u32) -> u32
{
    var _S35 : u32 = atomicLoad(&(atom_0[a_cs_0(b_17) + u32(1)]));
    return _S35 - u32(1);
}

fn il_path_2( b_18 : u32,  contact_4 : ptr<function, vec3<f32>>,  d_5 : ptr<function, vec3<f32>>,  speed_4 : ptr<function, f32>)
{
    var _S36 : u32 = lp_body_0(b_18);
    (*contact_4) = lp_0[_S36 + u32(2)].xyz;
    var r1_1 : vec4<f32> = lp_0[_S36 + u32(3)];
    (*d_5) = lp_0[_S36 + u32(3)].xyz;
    (*speed_4) = r1_1.w;
    return;
}

fn il_entry_1( b_19 : u32) -> u32
{
    var _S37 : u32 = atomicLoad(&(atom_0[a_strike_0() + u32(9) * b_19 + u32(8)]));
    return _S37;
}

fn il_path_3( b_20 : u32,  contact_5 : ptr<function, vec3<f32>>,  d_6 : ptr<function, vec3<f32>>,  speed_5 : ptr<function, f32>)
{
    var st_1 : u32 = strike_at_0(b_20);
    var rel_1 : vec3<f32> = frames_0[st_1 + u32(1)].xyz;
    var _S38 : f32 = length(rel_1);
    (*speed_5) = _S38;
    (*d_6) = rel_1 / vec3<f32>(max(_S38, 9.999999960041972e-13f));
    (*contact_5) = frames_0[st_1 + u32(2)].xyz;
    return;
}

fn isinf_0( x_1 : f32) -> bool
{
    var _S39 : u32 = (bitcast<u32>((x_1)));
    var _S40 : u32 = (_S39 & (u32(8388607)));
    var _S41 : bool;
    if(((((_S39 >> (u32(23)))) & (u32(255)))) == u32(255))
    {
        _S41 = _S40 == u32(0);
    }
    else
    {
        _S41 = false;
    }
    return _S41;
}

fn w_alive_0() -> u32
{
    return params_0.chunk_count_0;
}

fn w_label_0() -> u32
{
    return w_alive_0() + params_0.bond_count_0;
}

fn w_slot_0() -> u32
{
    return w_label_0() + params_0.chunk_count_0;
}

fn w_new_0() -> u32
{
    return w_slot_0() + params_0.chunk_count_0;
}

fn w_rank_0() -> u32
{
    return w_new_0() + params_0.chunk_count_0;
}

fn w_free_0() -> u32
{
    return w_rank_0() + params_0.chunk_count_0;
}

fn w_free_rank_0() -> u32
{
    return w_free_0() + params_0.body_count_0;
}

fn w_free_list_0() -> u32
{
    return w_free_rank_0() + params_0.body_count_0;
}

fn w_pulses_0() -> u32
{
    return w_free_list_0() + params_0.body_count_0 + u32(2050);
}

fn w_marks_0() -> u32
{
    return w_pulses_0() + u32(4) * params_0.chunk_count_0;
}

fn w_carry_0() -> u32
{
    return w_marks_0() + params_0.chunk_count_0;
}

fn w_il_tube_0() -> u32
{
    return w_carry_0() + u32(2) * params_0.chunk_count_0 + params_0.body_count_0;
}

fn w_host_breaks_0() -> u32
{
    return w_il_tube_0() + u32(2) * params_0.chunk_count_0;
}

fn w_cs_rows_0() -> u32
{
    return w_host_breaks_0() + u32(1) + params_0.bond_count_0;
}

fn cs_rows_0() -> u32
{
    return min(work_0[w_cs_rows_0()], params_0.cs_row_cap_0);
}

fn cs_row_0( r_3 : u32) -> u32
{
    return u32(8) * (params_0.cs_row_offset_0 + r_3);
}

fn cs_angular_0( b_21 : u32,  r_4 : vec3<f32>,  u_0 : vec3<f32>) -> f32
{
    var at_0 : u32 = u32(7) * b_21;
    var l_0 : vec3<f32> = rotate_0(conj_0(quat_of_0(bodies_0[at_0 + u32(1)])), cross(r_4, u_0));
    return dot(l_0 * bodies_0[at_0 + u32(2)].xyz, l_0);
}

fn cs_side_0( r_5 : u32,  side_0 : u32,  k_5 : ptr<function, u32>,  s_2 : ptr<function, u32>,  ob_0 : ptr<function, u32>,  co_0 : ptr<function, u32>,  p_1 : ptr<function, vec3<f32>>,  u_1 : ptr<function, vec3<f32>>,  v_2 : ptr<function, f32>,  m_eff_1 : ptr<function, f32>,  t_in_0 : ptr<function, f32>) -> bool
{
    (*t_in_0) = 0.0f;
    (*k_5) = u32(4294967295);
    (*s_2) = u32(4294967295);
    (*ob_0) = u32(4294967295);
    (*co_0) = u32(4294967295);
    var _S42 : vec3<f32> = vec3<f32>(0.0f);
    (*p_1) = _S42;
    (*u_1) = _S42;
    (*v_2) = 0.0f;
    (*m_eff_1) = 0.0f;
    var row_0 : u32 = cs_row_0(r_5);
    var ids_1 : vec4<u32> = (bitcast<vec4<u32>>((engine_contacts_0[row_0])));
    if((ids_1.w) == u32(0))
    {
        return false;
    }
    var _S43 : bool = side_0 == u32(0);
    var cm_0 : u32;
    if(_S43)
    {
        cm_0 = ids_1.x;
    }
    else
    {
        cm_0 = ids_1.y;
    }
    var _S44 : u32;
    if(_S43)
    {
        _S44 = ids_1.y;
    }
    else
    {
        _S44 = ids_1.x;
    }
    (*co_0) = _S44;
    var _S45 : u32 = collider_info_0[u32(2) * cm_0].x;
    (*k_5) = _S45;
    var _S46 : bool;
    if(_S45 == u32(4294967295))
    {
        _S46 = true;
    }
    else
    {
        _S46 = (*k_5) >= (params_0.chunk_count_0);
    }
    if(_S46)
    {
        _S46 = true;
    }
    else
    {
        _S46 = (collider_info_0[u32(2) * (*co_0)].z) != u32(2);
    }
    if(_S46)
    {
        return false;
    }
    (*s_2) = body_of_0((*k_5));
    var _S47 : u32 = (bitcast<u32>((colliders_0[u32(4) * (*co_0)].x)));
    (*ob_0) = _S47;
    if(_S47 == (*s_2))
    {
        _S46 = true;
    }
    else
    {
        _S46 = (*ob_0) >= (params_0.max_bodies_0);
    }
    if(_S46)
    {
        return false;
    }
    var launch_1 : u32 = collider_info_0[u32(2) * (*co_0) + u32(1)].w;
    if(launch_1 != u32(0))
    {
        _S46 = work_0[w_marks_0() + (*k_5)] == launch_1;
    }
    else
    {
        _S46 = false;
    }
    if(_S46)
    {
        return false;
    }
    var bs_0 : u32 = u32(7) * (*s_2);
    var bo_0 : u32 = u32(7) * (*ob_0);
    var inv_o_0 : f32 = bodies_0[bo_0].w;
    if(!(inv_o_0 > 0.0f))
    {
        return false;
    }
    var n_2 : vec3<f32> = engine_contacts_0[row_0 + u32(1)].xyz;
    var _S48 : vec3<f32>;
    if(_S43)
    {
        _S48 = (vec3<f32>(0) - n_2);
    }
    else
    {
        _S48 = n_2;
    }
    (*u_1) = _S48;
    var _S49 : Quat_0 = quat_of_0(bodies_0[bs_0 + u32(1)]);
    if(_S43)
    {
        _S48 = engine_contacts_0[row_0 + u32(2)].xyz;
    }
    else
    {
        _S48 = engine_contacts_0[row_0 + u32(3)].xyz;
    }
    var rs_0 : vec3<f32> = rotate_0(_S49, _S48);
    var _S50 : Quat_0 = quat_of_0(bodies_0[bo_0 + u32(1)]);
    if(_S43)
    {
        _S48 = engine_contacts_0[row_0 + u32(3)].xyz;
    }
    else
    {
        _S48 = engine_contacts_0[row_0 + u32(2)].xyz;
    }
    var ro_0 : vec3<f32> = rotate_0(_S50, _S48);
    var _S51 : vec3<f32> = bodies_0[bs_0].xyz + rs_0;
    (*p_1) = _S51;
    var gap_0 : f32 = dot(_S51 - (bodies_0[bo_0].xyz + ro_0), (*u_1));
    var _S52 : f32 = dot(bodies_0[bo_0 + u32(3)].xyz + cross(bodies_0[bo_0 + u32(4)].xyz, ro_0) - (bodies_0[bs_0 + u32(3)].xyz + cross(bodies_0[bs_0 + u32(4)].xyz, rs_0)), (*u_1));
    (*v_2) = _S52;
    if(!(_S52 > (params_0.strike_speed_0)))
    {
        return false;
    }
    var w_1 : f32 = bodies_0[bs_0].w + cs_angular_0((*s_2), rs_0, (*u_1)) + inv_o_0 + cs_angular_0((*ob_0), ro_0, (*u_1));
    if(!(w_1 > 0.0f))
    {
        return false;
    }
    (*m_eff_1) = 1.0f / w_1;
    (*t_in_0) = clamp(gap_0 / (*v_2), 0.0f, params_0.dt_0);
    return true;
}

fn cs_identity_0( r_6 : u32,  side_1 : u32) -> vec3<u32>
{
    var ids_2 : vec4<u32> = (bitcast<vec4<u32>>((engine_contacts_0[cs_row_0(r_6)])));
    var _S53 : vec3<u32>;
    if(side_1 == u32(0))
    {
        _S53 = vec3<u32>(ids_2.x, ids_2.y, u32(2) * ids_2.z);
    }
    else
    {
        _S53 = vec3<u32>(ids_2.y, ids_2.x, u32(2) * ids_2.z + u32(1));
    }
    return _S53;
}

fn cs_pick_0( r_7 : u32)
{
    if(r_7 >= (cs_rows_0()))
    {
        return;
    }
    var side_2 : u32 = u32(0);
    loop
    {
        if(side_2 < u32(2))
        {
        }
        else
        {
            break;
        }
        var k_6 : u32;
        var s_3 : u32;
        var ob_1 : u32;
        var co_1 : u32;
        var p_2 : vec3<f32>;
        var u_2 : vec3<f32>;
        var v_3 : f32;
        var m_eff_2 : f32;
        var t_in_1 : f32;
        var _S54 : bool = cs_side_0(r_7, side_2, &(k_6), &(s_3), &(ob_1), &(co_1), &(p_2), &(u_2), &(v_3), &(m_eff_2), &(t_in_1));
        var _S55 : bool;
        if(!_S54)
        {
            _S55 = true;
        }
        else
        {
            var _S56 : u32 = (bitcast<u32>((m_eff_2 * v_3)));
            var _S57 : u32 = atomicLoad(&(atom_0[a_cs_0(s_3)]));
            _S55 = _S56 != _S57;
        }
        if(_S55)
        {
            side_2 = side_2 + u32(1);
            continue;
        }
        var id_0 : vec3<u32> = cs_identity_0(r_7, side_2);
        var at_1 : u32 = a_cs_0(s_3);
        var _S58 : u32 = atomicLoad(&(atom_0[at_1 + u32(2)]));
        if((~_S58) != (id_0.x))
        {
            side_2 = side_2 + u32(1);
            continue;
        }
        var _S59 : u32 = atomicLoad(&(atom_0[at_1 + u32(9)]));
        if((~_S59) != (id_0.y))
        {
            side_2 = side_2 + u32(1);
            continue;
        }
        var _S60 : u32 = atomicLoad(&(atom_0[at_1 + u32(10)]));
        if((~_S60) != (id_0.z))
        {
            side_2 = side_2 + u32(1);
            continue;
        }
        atomicStore(&(atom_0[at_1 + u32(11)]), u32(2) * r_7 + side_2 + u32(1));
        side_2 = side_2 + u32(1);
    }
    return;
}

fn cs_pick_1( r_8 : u32)
{
    if(r_8 >= (cs_rows_0()))
    {
        return;
    }
    var side_3 : u32 = u32(0);
    loop
    {
        if(side_3 < u32(2))
        {
        }
        else
        {
            break;
        }
        var k_7 : u32;
        var s_4 : u32;
        var ob_2 : u32;
        var co_2 : u32;
        var p_3 : vec3<f32>;
        var u_3 : vec3<f32>;
        var v_4 : f32;
        var m_eff_3 : f32;
        var t_in_2 : f32;
        var _S61 : bool = cs_side_0(r_8, side_3, &(k_7), &(s_4), &(ob_2), &(co_2), &(p_3), &(u_3), &(v_4), &(m_eff_3), &(t_in_2));
        var _S62 : bool;
        if(!_S61)
        {
            _S62 = true;
        }
        else
        {
            var _S63 : u32 = (bitcast<u32>((m_eff_3 * v_4)));
            var _S64 : u32 = atomicLoad(&(atom_0[a_cs_0(s_4)]));
            _S62 = _S63 != _S64;
        }
        if(_S62)
        {
            side_3 = side_3 + u32(1);
            continue;
        }
        var id_1 : vec3<u32> = cs_identity_0(r_8, side_3);
        var at_2 : u32 = a_cs_0(s_4);
        var _S65 : u32 = atomicLoad(&(atom_0[at_2 + u32(2)]));
        if((~_S65) != (id_1.x))
        {
            side_3 = side_3 + u32(1);
            continue;
        }
        var _S66 : u32 = atomicLoad(&(atom_0[at_2 + u32(9)]));
        if((~_S66) != (id_1.y))
        {
            side_3 = side_3 + u32(1);
            continue;
        }
        var _S67 : u32 = atomicMax(&(atom_0[at_2 + u32(10)]), ~id_1.z);
        side_3 = side_3 + u32(1);
    }
    return;
}

fn cs_pick_2( r_9 : u32)
{
    if(r_9 >= (cs_rows_0()))
    {
        return;
    }
    var side_4 : u32 = u32(0);
    loop
    {
        if(side_4 < u32(2))
        {
        }
        else
        {
            break;
        }
        var k_8 : u32;
        var s_5 : u32;
        var ob_3 : u32;
        var co_3 : u32;
        var p_4 : vec3<f32>;
        var u_4 : vec3<f32>;
        var v_5 : f32;
        var m_eff_4 : f32;
        var t_in_3 : f32;
        var _S68 : bool = cs_side_0(r_9, side_4, &(k_8), &(s_5), &(ob_3), &(co_3), &(p_4), &(u_4), &(v_5), &(m_eff_4), &(t_in_3));
        var _S69 : bool;
        if(!_S68)
        {
            _S69 = true;
        }
        else
        {
            var _S70 : u32 = (bitcast<u32>((m_eff_4 * v_5)));
            var _S71 : u32 = atomicLoad(&(atom_0[a_cs_0(s_5)]));
            _S69 = _S70 != _S71;
        }
        if(_S69)
        {
            side_4 = side_4 + u32(1);
            continue;
        }
        var id_2 : vec3<u32> = cs_identity_0(r_9, side_4);
        var at_3 : u32 = a_cs_0(s_5);
        var _S72 : u32 = atomicLoad(&(atom_0[at_3 + u32(2)]));
        if((~_S72) != (id_2.x))
        {
            side_4 = side_4 + u32(1);
            continue;
        }
        var _S73 : u32 = atomicMax(&(atom_0[at_3 + u32(9)]), ~id_2.y);
        side_4 = side_4 + u32(1);
    }
    return;
}

fn cs_pick_3( r_10 : u32)
{
    if(r_10 >= (cs_rows_0()))
    {
        return;
    }
    var side_5 : u32 = u32(0);
    loop
    {
        if(side_5 < u32(2))
        {
        }
        else
        {
            break;
        }
        var k_9 : u32;
        var s_6 : u32;
        var ob_4 : u32;
        var co_4 : u32;
        var p_5 : vec3<f32>;
        var u_5 : vec3<f32>;
        var v_6 : f32;
        var m_eff_5 : f32;
        var t_in_4 : f32;
        var _S74 : bool = cs_side_0(r_10, side_5, &(k_9), &(s_6), &(ob_4), &(co_4), &(p_5), &(u_5), &(v_6), &(m_eff_5), &(t_in_4));
        var _S75 : bool;
        if(!_S74)
        {
            _S75 = true;
        }
        else
        {
            var _S76 : u32 = (bitcast<u32>((m_eff_5 * v_6)));
            var _S77 : u32 = atomicLoad(&(atom_0[a_cs_0(s_6)]));
            _S75 = _S76 != _S77;
        }
        if(_S75)
        {
            side_5 = side_5 + u32(1);
            continue;
        }
        var id_3 : vec3<u32> = cs_identity_0(r_10, side_5);
        var at_4 : u32 = a_cs_0(s_6);
        var _S78 : u32 = atomicMax(&(atom_0[at_4 + u32(2)]), ~id_3.x);
        side_5 = side_5 + u32(1);
    }
    return;
}

struct IlPlace_0
{
     along_0 : f32,
     radial_0 : f32,
     entry_0 : bool,
     crossed_0 : bool,
};

fn structure_pose_1( slot_2 : u32,  b_22 : u32,  q_8 : ptr<function, Quat_0>,  origin_2 : ptr<function, vec3<f32>>)
{
    var _S79 : u32 = u32(2) * slot_2;
    var com_1 : vec3<f32> = frames_0[_S79].xyz;
    var _S80 : Quat_0 = normalized_0(quat_mul_0(rot_from_rubble_0(quat_of_0(bodies_0[b_22 + u32(1)])), conj_0(quat_of_0(frames_0[_S79 + u32(1)]))));
    (*q_8) = _S80;
    (*origin_2) = from_rubble_0(bodies_0[b_22].xyz) - rotate_0(_S80, com_1);
    return;
}

fn chunk_box_world_1( k_10 : u32,  q_9 : ptr<function, Quat_0>) -> vec3<f32>
{
    var slot_3 : u32 = body_of_0(k_10);
    var origin_3 : vec3<f32>;
    structure_pose_0(slot_3, u32(7) * slot_3, &((*q_9)), &(origin_3));
    return origin_3 + rotate_0((*q_9), geometry_0[u32(3) * k_10].xyz);
}

fn il_crossed_0( k_11 : u32,  a_1 : vec3<f32>,  d_7 : vec3<f32>,  length_0 : f32,  r_11 : f32) -> bool
{
    var q_10 : Quat_0;
    var cc_0 : vec3<f32> = chunk_box_world_1(k_11, &(q_10));
    var _S81 : u32 = u32(3) * k_11;
    var half_0 : vec3<f32> = geometry_0[_S81 + u32(1)].xyz;
    var _S82 : Quat_0 = conj_0(normalized_0(quat_mul_0(q_10, quat_of_0(geometry_0[_S81 + u32(2)]))));
    var al_0 : vec3<f32> = rotate_0(_S82, a_1 - cc_0);
    var ul_0 : vec3<f32> = rotate_0(_S82, d_7);
    var lo_0 : f32 = 0.0f;
    var hi_0 : f32 = length_0;
    var pass_0 : u32 = u32(0);
    loop
    {
        if(pass_0 < u32(40))
        {
        }
        else
        {
            break;
        }
        var _S83 : f32 = hi_0 - lo_0;
        var m1_0 : f32 = lo_0 + _S83 / 3.0f;
        var m2_0 : f32 = hi_0 - _S83 / 3.0f;
        var _S84 : vec3<f32> = vec3<f32>(0.0f);
        var e1_0 : vec3<f32> = max(abs(al_0 + ul_0 * vec3<f32>(m1_0)) - half_0, _S84);
        var e2_0 : vec3<f32> = max(abs(al_0 + ul_0 * vec3<f32>(m2_0)) - half_0, _S84);
        if((dot(e1_0, e1_0)) <= (dot(e2_0, e2_0)))
        {
            hi_0 = m2_0;
        }
        else
        {
            lo_0 = m1_0;
        }
        pass_0 = pass_0 + u32(1);
    }
    var e_1 : vec3<f32> = max(abs(al_0 + ul_0 * vec3<f32>((0.5f * (lo_0 + hi_0)))) - half_0, vec3<f32>(0.0f));
    return (dot(e_1, e_1)) < (0.99980002641677856f * r_11 * r_11);
}

fn il_place_0( k_12 : u32,  entry_1 : u32,  contact_6 : vec3<f32>,  d_8 : vec3<f32>,  r_12 : f32,  h_0 : f32) -> IlPlace_0
{
    var slot_4 : u32 = body_of_0(k_12);
    var q_11 : Quat_0;
    var origin_4 : vec3<f32>;
    structure_pose_1(slot_4, u32(7) * slot_4, &(q_11), &(origin_4));
    var rel_2 : vec3<f32> = origin_4 + rotate_0(q_11, chunks_0[u32(4) * k_12].xyz) - contact_6;
    var p_6 : IlPlace_0;
    var _S85 : f32 = dot(rel_2, d_8);
    p_6.along_0 = _S85;
    p_6.radial_0 = length(rel_2 - d_8 * vec3<f32>(_S85));
    p_6.entry_0 = k_12 == entry_1;
    p_6.crossed_0 = il_crossed_0(k_12, contact_6 - d_8 * vec3<f32>(r_12), d_8, h_0 + 2.0f * r_12, r_12);
    return p_6;
}

fn il_plug_0( outcome_0 : u32,  r_13 : f32,  h_1 : f32,  p_7 : IlPlace_0) -> bool
{
    var _S86 : bool;
    if(((outcome_0 & (u32(8)))) != u32(0))
    {
        if(p_7.entry_0)
        {
            _S86 = true;
        }
        else
        {
            _S86 = p_7.crossed_0;
        }
        if(_S86)
        {
            _S86 = true;
        }
        else
        {
            if((p_7.along_0) >= 0.0f)
            {
                _S86 = (p_7.along_0) <= h_1;
            }
            else
            {
                _S86 = false;
            }
            if(_S86)
            {
                _S86 = (p_7.radial_0) <= (r_13 + p_7.along_0);
            }
            else
            {
                _S86 = false;
            }
        }
    }
    else
    {
        _S86 = false;
    }
    return _S86;
}

fn il_scab_0( outcome_1 : u32,  r_14 : f32,  h_2 : f32,  scab_0 : f32,  p_8 : IlPlace_0) -> bool
{
    var _S87 : bool;
    if(((outcome_1 & (u32(4)))) != u32(0))
    {
        _S87 = (p_8.along_0) >= (h_2 - scab_0);
    }
    else
    {
        _S87 = false;
    }
    if(_S87)
    {
        _S87 = (p_8.along_0) <= h_2;
    }
    else
    {
        _S87 = false;
    }
    if(_S87)
    {
        _S87 = (p_8.radial_0) <= (r_14 + h_2);
    }
    else
    {
        _S87 = false;
    }
    return _S87;
}

fn il_crater_0( outcome_2 : u32,  r_15 : f32,  depth_0 : f32,  a_2 : f32,  p_9 : IlPlace_0) -> bool
{
    var _S88 : bool;
    if(((outcome_2 & (u32(2)))) != u32(0))
    {
        _S88 = (p_9.along_0) >= 0.0f;
    }
    else
    {
        _S88 = false;
    }
    if(_S88)
    {
        _S88 = (p_9.along_0) <= depth_0;
    }
    else
    {
        _S88 = false;
    }
    if(_S88)
    {
        _S88 = (p_9.radial_0) <= (max(r_15, a_2));
    }
    else
    {
        _S88 = false;
    }
    return _S88;
}

fn a_strike_dist_0() -> u32
{
    return a_cs_0(u32(0)) + u32(12) * params_0.body_count_0;
}

fn a_events_0() -> u32
{
    return a_strike_dist_0() + params_0.chunk_count_0;
}

fn event_broken_0( bond_0 : u32)
{
    if((params_0.ev_broken_cap_0) == u32(0))
    {
        return;
    }
    var _S89 : u32 = a_counters_0();
    var i_0 : u32 = atomicAdd(&(atom_0[_S89 + u32(20)]), u32(1));
    if(i_0 < (params_0.ev_broken_cap_0))
    {
        atomicStore(&(atom_0[a_events_0() + i_0]), bond_0);
    }
    else
    {
        var _S90 : u32 = atomicOr(&(atom_0[_S89 + u32(3)]), u32(128));
    }
    return;
}

fn il_breaks_0( i_1 : u32)
{
    var cut_0 : bool;
    if(i_1 >= (params_0.bond_count_0))
    {
        cut_0 = true;
    }
    else
    {
        cut_0 = work_0[w_alive_0() + i_1] == u32(0);
    }
    if(cut_0)
    {
        return;
    }
    var bond_1 : vec4<u32> = bonds_0[i_1];
    var _S91 : u32 = bond_1.x;
    var b_23 : u32 = body_of_0(_S91);
    var _S92 : bool = il_struck_0(b_23);
    if(!_S92)
    {
        return;
    }
    var _S93 : u32 = lp_body_0(b_23);
    var s0_0 : vec4<f32> = lp_0[_S93];
    var s1_0 : vec4<f32> = lp_0[_S93 + u32(1)];
    var outcome_3 : u32 = (bitcast<u32>((lp_0[_S93].w)));
    if(((outcome_3 & (u32(14)))) == u32(0))
    {
        return;
    }
    var contact_7 : vec3<f32>;
    var d_9 : vec3<f32>;
    var speed_6 : f32;
    il_path_2(b_23, &(contact_7), &(d_9), &(speed_6));
    var entry_2 : u32 = il_entry_0(b_23);
    var _S94 : f32 = max(il_striker_0(b_23).radius_0, 0.00100000004749745f);
    var h_3 : f32 = s0_0.x;
    var pa_0 : IlPlace_0 = il_place_0(_S91, entry_2, contact_7, d_9, _S94, h_3);
    var pb_0 : IlPlace_0 = il_place_0(bond_1.y, entry_2, contact_7, d_9, _S94, h_3);
    if((il_plug_0(outcome_3, _S94, h_3, pa_0)) != (il_plug_0(outcome_3, _S94, h_3, pb_0)))
    {
        cut_0 = true;
    }
    else
    {
        var _S95 : f32 = s1_0.y;
        cut_0 = (il_scab_0(outcome_3, _S94, h_3, _S95, pa_0)) != (il_scab_0(outcome_3, _S94, h_3, _S95, pb_0));
    }
    if(cut_0)
    {
        cut_0 = true;
    }
    else
    {
        cut_0 = il_crater_0(outcome_3, _S94, s1_0.x, s1_0.z, pa_0);
    }
    if(cut_0)
    {
        cut_0 = true;
    }
    else
    {
        cut_0 = il_crater_0(outcome_3, _S94, s1_0.x, s1_0.z, pb_0);
    }
    if(cut_0)
    {
        work_0[w_alive_0() + i_1] = u32(0);
        var _S96 : u32 = atomicOr(&(atom_0[a_dirty_0() + b_23]), u32(1));
        var _S97 : u32 = a_counters_0();
        var _S98 : u32 = atomicAdd(&(atom_0[_S97]), u32(1));
        var _S99 : u32 = atomicAdd(&(atom_0[_S97 + u32(1)]), u32(1));
        event_broken_0(i_1);
        var _S100 : u32 = atomicAdd(&(atom_0[_S97 + u32(17)]), u32(1));
    }
    return;
}

fn to_rubble_0( v_7 : vec3<f32>) -> vec3<f32>
{
    return vec3<f32>(v_7.x, v_7.z, - v_7.y);
}

fn read64_0( at_5 : u32,  scale_0 : f32) -> f32
{
    var _S101 : u32 = atomicLoad(&(atom_0[at_5 + u32(1)]));
    var hi_1 : i32 = (bitcast<i32>((_S101)));
    var lo_1 : u32 = atomicLoad(&(atom_0[at_5]));
    return (f32(hi_1) * 4.294967296e+09f + f32(lo_1)) / scale_0;
}

fn il_carry_0( k_13 : u32)
{
    if(k_13 >= (params_0.chunk_count_0))
    {
        return;
    }
    var _S102 : u32 = w_carry_0() + k_13;
    var c_2 : u32 = work_0[_S102];
    if(work_0[_S102] == u32(0))
    {
        return;
    }
    work_0[_S102] = u32(0);
    var b0_0 : u32 = c_2 - u32(1);
    var _S103 : bool = il_struck_0(b0_0);
    if(!_S103)
    {
        return;
    }
    var contact_8 : vec3<f32>;
    var d_10 : vec3<f32>;
    var speed_7 : f32;
    il_path_2(b0_0, &(contact_8), &(d_10), &(speed_7));
    var dr_0 : vec3<f32> = to_rubble_0(d_10);
    var sk_0 : IlStriker_0 = il_striker_0(b0_0);
    var plug_mass_0 : f32 = read64_0(a_il_0(b0_0) + u32(2), params_0.scale_m_0);
    var v_wall_0 : vec3<f32> = bodies_0[u32(7) * b0_0 + u32(3)].xyz;
    var _S104 : u32 = u32(7) * sk_0.body_0;
    var v_shot_0 : vec3<f32> = bodies_0[_S104 + u32(3)].xyz;
    var closing_0 : f32 = dot(v_shot_0 - v_wall_0, dr_0);
    var v_r_0 : f32 = sk_0.mass_0 * closing_0 / (sk_0.mass_0 + plug_mass_0);
    var _S105 : vec3<f32> = v_shot_0 + dr_0 * vec3<f32>((v_r_0 - closing_0));
    var _S106 : vec3<f32> = v_wall_0 + dr_0 * vec3<f32>(v_r_0);
    var _S107 : vec3<f32> = bodies_0[_S104].xyz + dr_0 * vec3<f32>(((speed_7 - v_r_0) * clamp(il_t_in_0(b0_0), 0.0f, params_0.dt_0)));
    var _S108 : u32 = body_of_0(k_13);
    var region_0 : u32 = u32(0);
    loop
    {
        if(region_0 < u32(2))
        {
        }
        else
        {
            break;
        }
        var s_at_0 : u32 = u32(7) * (sk_0.body_0 + region_0 * params_0.max_bodies_0);
        bodies_0[s_at_0].x = _S107.x;
        bodies_0[s_at_0].y = _S107.y;
        bodies_0[s_at_0].z = _S107.z;
        bodies_0[s_at_0 + u32(3)].x = _S105.x;
        bodies_0[s_at_0 + u32(3)].y = _S105.y;
        bodies_0[s_at_0 + u32(3)].z = _S105.z;
        bodies_0[u32(7) * (_S108 + region_0 * params_0.max_bodies_0) + u32(3)].x = _S106.x;
        bodies_0[u32(7) * (_S108 + region_0 * params_0.max_bodies_0) + u32(3)].y = _S106.y;
        bodies_0[u32(7) * (_S108 + region_0 * params_0.max_bodies_0) + u32(3)].z = _S106.z;
        region_0 = region_0 + u32(1);
    }
    return;
}

fn add64_0( at_6 : u32,  value_0 : f32,  scale_1 : f32)
{
    var x_2 : f32 = round(value_0 * scale_1);
    var x_3 : f32;
    if(!((abs(x_2)) < 1.073741824e+09f))
    {
        var _S109 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(2));
        x_3 = 0.0f;
    }
    else
    {
        x_3 = x_2;
    }
    var v_8 : i32 = i32(x_3);
    var lo_2 : u32 = (bitcast<u32>((v_8)));
    var old_0 : u32 = atomicAdd(&(atom_0[at_6]), lo_2);
    var carry_0 : u32;
    if((old_0 + lo_2) < old_0)
    {
        carry_0 = u32(1);
    }
    else
    {
        carry_0 = u32(0);
    }
    var _S110 : u32;
    if(v_8 < i32(0))
    {
        _S110 = u32(4294967295);
    }
    else
    {
        _S110 = u32(0);
    }
    var hi_2 : u32 = _S110 + carry_0;
    if(hi_2 != u32(0))
    {
        var _S111 : u32 = atomicAdd(&(atom_0[at_6 + u32(1)]), hi_2);
    }
    return;
}

fn il_mark_0( k_14 : u32)
{
    if(k_14 >= (params_0.chunk_count_0))
    {
        return;
    }
    var b_24 : u32 = body_of_0(k_14);
    var _S112 : bool = il_struck_0(b_24);
    if(!_S112)
    {
        return;
    }
    var _S113 : u32 = lp_body_0(b_24);
    var s0_1 : vec4<f32> = lp_0[_S113];
    var s1_1 : vec4<f32> = lp_0[_S113 + u32(1)];
    var outcome_4 : u32 = (bitcast<u32>((lp_0[_S113].w)));
    if(((outcome_4 & (u32(14)))) == u32(0))
    {
        return;
    }
    var contact_9 : vec3<f32>;
    var d_11 : vec3<f32>;
    var speed_8 : f32;
    il_path_2(b_24, &(contact_9), &(d_11), &(speed_8));
    var entry_3 : u32 = il_entry_0(b_24);
    var sk_1 : IlStriker_0 = il_striker_0(b_24);
    var _S114 : f32 = max(sk_1.radius_0, 0.00100000004749745f);
    var _S115 : f32 = s0_1.x;
    var p_10 : IlPlace_0 = il_place_0(k_14, entry_3, contact_9, d_11, _S114, _S115);
    var plug_0 : bool = il_plug_0(outcome_4, _S114, _S115, p_10);
    if((sk_1.launch_0) != u32(0))
    {
        var t_3 : vec2<f32> = il_interval_0(k_14, contact_9 - d_11 * vec3<f32>(sk_1.bound_0), d_11, sk_1.bound_0);
        var _S116 : f32 = t_3.x;
        var _S117 : f32 = t_3.y;
        var path_0 : bool;
        if(_S116 <= _S117)
        {
            path_0 = _S116 <= (_S115 + 2.0f * sk_1.bound_0);
        }
        else
        {
            path_0 = false;
        }
        if(path_0)
        {
            path_0 = _S117 >= 0.0f;
        }
        else
        {
            path_0 = false;
        }
        if(plug_0)
        {
            path_0 = true;
        }
        if(path_0)
        {
            path_0 = true;
        }
        else
        {
            path_0 = il_scab_0(outcome_4, _S114, _S115, s1_1.y, p_10);
        }
        if(path_0)
        {
            path_0 = true;
        }
        else
        {
            path_0 = il_crater_0(outcome_4, _S114, s1_1.x, s1_1.z, p_10);
        }
        if(path_0)
        {
            work_0[w_marks_0() + k_14] = sk_1.launch_0;
        }
    }
    if(plug_0)
    {
        work_0[w_carry_0() + k_14] = b_24 + u32(1);
        add64_0(a_il_0(b_24) + u32(2), chunks_0[u32(4) * k_14].w, params_0.scale_m_0);
    }
    return;
}

struct JointMaterial_0
{
     strength_0 : vec4<f32>,
     energy_0 : vec4<f32>,
     dif_0 : vec4<f32>,
     misc_0 : vec4<f32>,
     kind_flags_0 : vec4<u32>,
};

fn fdiv_0( a_3 : f32,  b_25 : f32) -> f32
{
    return a_3 / b_25;
}

fn fpow_0( a_4 : f32,  b_26 : f32) -> f32
{
    return pow(a_4, b_26);
}

fn dif_factor_0( mat_0 : JointMaterial_0,  strain_rate_0 : f32) -> f32
{
    var r_16 : f32 = abs(strain_rate_0);
    var ref_0 : f32 = mat_0.dif_0.x;
    if(r_16 <= ref_0)
    {
        return 1.0f;
    }
    var _S118 : f32 = mat_0.dif_0.z;
    var f_0 : f32;
    if(r_16 <= _S118)
    {
        f_0 = fpow_0(fdiv_0(r_16, ref_0), mat_0.dif_0.y);
    }
    else
    {
        f_0 = fpow_0(fdiv_0(_S118, ref_0), mat_0.dif_0.y) * fpow_0(fdiv_0(r_16, _S118), mat_0.dif_0.w);
    }
    return clamp(f_0, 1.0f, mat_0.misc_0.x);
}

fn il_impulse_0( b_27 : u32,  sb_0 : u32,  m_shot_0 : f32,  contact_10 : vec3<f32>,  d_12 : vec3<f32>,  j_0 : f32)
{
    var jr_0 : vec3<f32> = to_rubble_0(d_12) * vec3<f32>(j_0);
    var at_7 : u32 = u32(7) * b_27;
    var inv_mass_1 : f32 = bodies_0[at_7].w;
    var _S119 : vec3<f32> = jr_0 * vec3<f32>(inv_mass_1);
    var _S120 : vec3<f32> = vec3<f32>(0.0f);
    var dw_0 : vec3<f32>;
    if(inv_mass_1 > 0.0f)
    {
        var q_12 : Quat_0 = quat_of_0(bodies_0[at_7 + u32(1)]);
        dw_0 = rotate_0(q_12, bodies_0[at_7 + u32(2)].xyz * rotate_0(conj_0(q_12), cross(to_rubble_0(contact_10) - bodies_0[at_7].xyz, jr_0)));
    }
    else
    {
        dw_0 = _S120;
    }
    var region_1 : u32 = u32(0);
    loop
    {
        if(region_1 < u32(2))
        {
        }
        else
        {
            break;
        }
        var s_at_1 : u32 = u32(7) * (sb_0 + region_1 * params_0.max_bodies_0) + u32(3);
        var _S121 : vec3<f32> = bodies_0[s_at_1].xyz - jr_0 / vec3<f32>(m_shot_0);
        bodies_0[s_at_1].x = _S121.x;
        bodies_0[s_at_1].y = _S121.y;
        bodies_0[s_at_1].z = _S121.z;
        var w_at_0 : u32 = u32(7) * (b_27 + region_1 * params_0.max_bodies_0);
        var _S122 : u32 = w_at_0 + u32(3);
        var _S123 : vec3<f32> = bodies_0[_S122].xyz + _S119;
        bodies_0[_S122].x = _S123.x;
        bodies_0[_S122].y = _S123.y;
        bodies_0[_S122].z = _S123.z;
        var _S124 : u32 = w_at_0 + u32(4);
        var _S125 : vec3<f32> = bodies_0[_S124].xyz + dw_0;
        bodies_0[_S124].x = _S125.x;
        bodies_0[_S124].y = _S125.y;
        bodies_0[_S124].z = _S125.z;
        region_1 = region_1 + u32(1);
    }
    return;
}

fn il_strike_0( b_28 : u32)
{
    var damage_0 : bool;
    if(b_28 >= (params_0.body_count_0))
    {
        damage_0 = true;
    }
    else
    {
        var _S126 : bool = il_struck_0(b_28);
        damage_0 = !_S126;
    }
    if(damage_0)
    {
        return;
    }
    var t_in_5 : f32 = il_t_in_0(b_28);
    var entry_4 : u32 = il_entry_0(b_28);
    var contact_11 : vec3<f32>;
    var d_13 : vec3<f32>;
    var speed_9 : f32;
    il_path_2(b_28, &(contact_11), &(d_13), &(speed_9));
    var sk_2 : IlStriker_0 = il_striker_0(b_28);
    var _S127 : f32 = max(sk_2.radius_0, 0.00100000004749745f);
    if((sk_2.launch_0) != u32(0))
    {
        damage_0 = work_0[w_marks_0() + entry_4] == (sk_2.launch_0);
    }
    else
    {
        damage_0 = false;
    }
    if(damage_0)
    {
        var _S128 : u32 = lp_body_0(b_28);
        var _S129 : vec4<f32> = vec4<f32>(0.0f);
        lp_0[_S128] = _S129;
        lp_0[_S128 + u32(1)] = _S129;
        return;
    }
    var _S130 : u32 = atomicLoad(&(atom_0[a_il_0(b_28)]));
    var _S131 : f32 = max((bitcast<f32>((_S130))) - _S127, 9.99999997475242708e-07f);
    var o_2 : u32 = params_0.ext_chunks_0 + u32(4) * entry_4;
    var mat0_0 : vec4<f32> = ext_0[o_2 + u32(1)];
    var dm_0 : JointMaterial_0;
    var _S132 : vec4<f32> = vec4<f32>(0.0f);
    dm_0.strength_0 = _S132;
    dm_0.energy_0 = _S132;
    dm_0.dif_0 = ext_0[o_2 + u32(2)];
    var mat3_0 : vec4<f32> = ext_0[o_2 + u32(3)];
    var _S133 : f32 = mat3_0.x;
    dm_0.misc_0 = vec4<f32>(_S133, 0.0f, 0.0f, 0.0f);
    dm_0.kind_flags_0 = vec4<u32>(u32(0));
    var nu_0 : f32 = mat3_0.y;
    var e_target_0 : f32 = mat3_0.z / (1.0f - nu_0 * nu_0);
    var e_star_0 : f32 = 1.0f / (1.0f / sk_2.modulus_0 + 1.0f / e_target_0);
    var _S134 : f32 = max(speed_9, 0.00100000004749745f);
    var _S135 : f32 = sqrt(_S127);
    var h0_0 : f32 = pow(15.0f * sk_2.m_eff_0 * _S134 * _S134 / (16.0f * e_star_0 * _S135), 0.40000000596046448f);
    var t_c_0 : f32 = 2.94000005722045898f * h0_0 / _S134;
    var force_0 : f32 = 1.33333337306976318f * e_star_0 * _S135 * pow(h0_0, 1.5f);
    var a_5 : f32 = sqrt(_S127 * h0_0);
    var p0_0 : f32 = 3.0f * force_0 / (6.28318548202514648f * a_5 * a_5);
    var ring_0 : f32 = (1.0f - 2.0f * nu_0) * p0_0 / 3.0f;
    var k_15 : f32;
    if(_S133 > 0.0f)
    {
        k_15 = dif_factor_0(dm_0, _S134 / _S131);
    }
    else
    {
        k_15 = 1.0f;
    }
    var ft_0 : f32 = k_15 * mat0_0.y;
    var fc_0 : f32 = k_15 * mat0_0.z;
    var tau_0 : f32 = k_15 * mat0_0.w;
    if(p0_0 > fc_0)
    {
        damage_0 = true;
    }
    else
    {
        damage_0 = ring_0 > ft_0;
    }
    var _S136 : f32 = fc_0 * (3.14159274101257324f * _S127 * _S127);
    var _S137 : f32 = min(_S136 * _S131, 1.57079637050628662f * (2.0f * _S127 + _S131) * _S131 * _S131 * tau_0);
    var _S138 : f32 = 2.0f * _S137;
    var v_bl_0 : f32 = sqrt(_S138 / sk_2.m_eff_0);
    var perforate_0 : bool;
    if(damage_0)
    {
        perforate_0 = _S134 >= v_bl_0;
    }
    else
    {
        perforate_0 = false;
    }
    var r2_0 : f32 = _S127 + _S131;
    var _S139 : f32 = mat0_0.x;
    var plug_1 : f32 = _S139 * 3.14159274101257324f * _S131 / 3.0f * (_S127 * _S127 + _S127 * r2_0 + r2_0 * r2_0);
    var v_res_0 : f32;
    if(perforate_0)
    {
        v_res_0 = sk_2.mass_0 / (sk_2.mass_0 + plug_1) * sqrt(max(_S134 * _S134 - v_bl_0 * v_bl_0, 0.0f));
    }
    else
    {
        v_res_0 = 0.0f;
    }
    var spall_0 : bool;
    if(damage_0)
    {
        spall_0 = !perforate_0;
    }
    else
    {
        spall_0 = false;
    }
    var depth_1 : f32;
    if(spall_0)
    {
        depth_1 = min(0.5f * sk_2.m_eff_0 * _S134 * _S134 / _S136, _S131);
    }
    else
    {
        depth_1 = 0.0f;
    }
    var crater_0 : bool = depth_1 > a_5;
    var c_3 : f32 = sqrt(e_target_0 / _S139);
    var z_t_0 : f32 = _S139 * c_3;
    var rho_p_0 : f32 = sk_2.mass_0 / (4.18879032135009766f * _S127 * _S127 * _S127);
    var z_p_0 : f32 = rho_p_0 * sqrt(sk_2.modulus_0 / rho_p_0);
    var mean_pressure_0 : f32 = force_0 / (3.14159274101257324f * a_5 * a_5);
    var _S140 : f32 = min(min(z_t_0 * _S134 * z_p_0 / (z_p_0 + z_t_0), mean_pressure_0), fc_0);
    var source_radius_0 : f32;
    if(mean_pressure_0 > fc_0)
    {
        source_radius_0 = max(a_5, _S127);
    }
    else
    {
        source_radius_0 = a_5;
    }
    var pulse_0 : f32 = c_3 * t_c_0;
    var back_0 : f32 = _S140 * min(source_radius_0 / _S131, 1.0f) * min(2.0f * _S131 / pulse_0, 1.0f);
    if(damage_0)
    {
        spall_0 = !perforate_0;
    }
    else
    {
        spall_0 = false;
    }
    if(spall_0)
    {
        spall_0 = back_0 > ft_0;
    }
    else
    {
        spall_0 = false;
    }
    var scab_1 : f32;
    if(spall_0)
    {
        scab_1 = 0.5f * min(pulse_0, _S131);
    }
    else
    {
        scab_1 = 0.0f;
    }
    var region_2 : u32;
    if(damage_0)
    {
        region_2 = u32(1);
    }
    else
    {
        region_2 = u32(0);
    }
    var _S141 : u32;
    if(crater_0)
    {
        _S141 = u32(2);
    }
    else
    {
        _S141 = u32(0);
    }
    var _S142 : u32 = (region_2 | (_S141));
    if(spall_0)
    {
        region_2 = u32(4);
    }
    else
    {
        region_2 = u32(0);
    }
    var _S143 : u32 = (_S142 | (region_2));
    if(perforate_0)
    {
        region_2 = u32(8);
    }
    else
    {
        region_2 = u32(0);
    }
    var _S144 : u32 = lp_body_0(b_28);
    lp_0[_S144] = vec4<f32>(_S131, v_bl_0, v_res_0, (bitcast<f32>(((_S143 | (region_2))))));
    if(crater_0)
    {
        k_15 = depth_1;
    }
    else
    {
        k_15 = 0.0f;
    }
    lp_0[_S144 + u32(1)] = vec4<f32>(k_15, scab_1, a_5, _S137);
    if(perforate_0)
    {
        var _S145 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(14)]), u32(1));
    }
    else
    {
        if(spall_0)
        {
            var _S146 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(13)]), u32(1));
        }
        else
        {
            if(crater_0)
            {
                var _S147 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(12)]), u32(1));
            }
            else
            {
                var _S148 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(11)]), u32(1));
            }
        }
    }
    if(perforate_0)
    {
        if((params_0.fracture_work_0) != u32(0))
        {
            il_impulse_0(b_28, sk_2.body_0, sk_2.mass_0, contact_11, d_13, sk_2.m_eff_0 * (_S134 - sqrt(max(_S134 * _S134 - _S138 / sk_2.m_eff_0, 0.0f))));
        }
    }
    else
    {
        if(damage_0)
        {
            il_impulse_0(b_28, sk_2.body_0, sk_2.mass_0, contact_11, d_13, sk_2.m_eff_0 * _S134);
            var _S149 : vec3<f32> = to_rubble_0(d_13) * vec3<f32>((_S134 * clamp(t_in_5, 0.0f, params_0.dt_0)));
            region_2 = u32(0);
            loop
            {
                if(region_2 < u32(2))
                {
                }
                else
                {
                    break;
                }
                var _S150 : u32 = u32(7) * (sk_2.body_0 + region_2 * params_0.max_bodies_0);
                var _S151 : vec3<f32> = bodies_0[_S150].xyz + _S149;
                bodies_0[_S150].x = _S151.x;
                bodies_0[_S150].y = _S151.y;
                bodies_0[_S150].z = _S151.z;
                region_2 = region_2 + u32(1);
            }
        }
    }
    return;
}

var<workgroup> g_group_uniform_0 : u32;

fn group_uniform_0( value_1 : u32,  thread_0 : u32) -> u32
{
    if(thread_0 == u32(0))
    {
        g_group_uniform_0 = value_1;
    }
    var _S152 : u32 = (workgroupUniformLoad(&((g_group_uniform_0))));
    return _S152;
}

fn group_uniform_float_0( value_2 : f32,  thread_1 : u32) -> f32
{
    var _S153 : u32 = group_uniform_0((bitcast<u32>((value_2))), thread_1);
    return (bitcast<f32>((_S153)));
}

var<workgroup> g_il_best_0 : array<f32, i32(64)>;

fn il_run_0( b_29 : u32,  i_2 : u32)
{
    var _S154 : bool = il_struck_0(b_29);
    var r_17 : u32;
    if(_S154)
    {
        r_17 = u32(1);
    }
    else
    {
        r_17 = u32(0);
    }
    var _S155 : u32 = group_uniform_0(r_17, i_2);
    if(_S155 == u32(0))
    {
        return;
    }
    var _S156 : f32 = 0.00100000004749745f + 0.01999999955296516f * il_striker_0(b_29).radius_0;
    var _S157 : u32 = a_il_0(b_29);
    var _S158 : u32 = atomicLoad(&(atom_0[_S157 + u32(4)]));
    var count_0 : u32 = atomicLoad(&(atom_0[_S157 + u32(1)]));
    var _S159 : u32 = atomicLoad(&(atom_0[_S157]));
    var _S160 : f32 = group_uniform_float_0((bitcast<f32>((_S159))), i_2);
    var rounds_0 : u32 = group_uniform_0(count_0, i_2);
    var end_0 : f32 = _S160;
    r_17 = u32(0);
    loop
    {
        if(r_17 <= rounds_0)
        {
        }
        else
        {
            break;
        }
        var best_0 : f32 = end_0;
        var j_1 : u32 = i_2;
        loop
        {
            if(j_1 < count_0)
            {
            }
            else
            {
                break;
            }
            var at_8 : u32 = w_il_tube_0() + u32(2) * (_S158 + j_1);
            if((bitcast<f32>((work_0[at_8]))) <= (end_0 + _S156))
            {
                best_0 = max(best_0, (bitcast<f32>((work_0[at_8 + u32(1)]))));
            }
            j_1 = j_1 + u32(64);
        }
        g_il_best_0[i_2] = best_0;
        workgroupBarrier();
        var step_1 : u32 = u32(32);
        loop
        {
            if(step_1 > u32(0))
            {
            }
            else
            {
                break;
            }
            if(i_2 < step_1)
            {
                g_il_best_0[i_2] = max(g_il_best_0[i_2], g_il_best_0[i_2 + step_1]);
            }
            workgroupBarrier();
            step_1 = (step_1 >> (u32(1)));
        }
        var next_0 : f32 = group_uniform_float_0(g_il_best_0[i32(0)], i_2);
        workgroupBarrier();
        if(!(next_0 > end_0))
        {
            break;
        }
        var _S161 : u32 = r_17 + u32(1);
        end_0 = next_0;
        r_17 = _S161;
    }
    if(i_2 == u32(0))
    {
        atomicStore(&(atom_0[_S157]), (bitcast<u32>((end_0))));
        if(r_17 > rounds_0)
        {
            var _S162 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(256));
        }
    }
    return;
}

fn il_tube_collect_0( k_16 : u32)
{
    var b_30 : u32;
    var t_4 : vec2<f32>;
    var _S163 : bool = il_tube_0(k_16, &(b_30), &(t_4));
    if(!_S163)
    {
        return;
    }
    var _S164 : u32 = w_il_tube_0();
    var _S165 : u32 = atomicLoad(&(atom_0[a_il_0(b_30) + u32(4)]));
    var _S166 : u32 = atomicAdd(&(atom_0[a_il_0(b_30) + u32(5)]), u32(1));
    var at_9 : u32 = _S164 + u32(2) * (_S165 + _S166);
    work_0[at_9] = (bitcast<u32>((t_4.x)));
    work_0[at_9 + u32(1)] = (bitcast<u32>((t_4.y)));
    return;
}

fn il_tube_base_0( b_31 : u32)
{
    var _S167 : bool;
    if(b_31 < (params_0.body_count_0))
    {
        var _S168 : bool = il_struck_0(b_31);
        _S167 = _S168;
    }
    else
    {
        _S167 = false;
    }
    if(_S167)
    {
        var _S169 : u32 = a_il_0(b_31);
        var _S170 : u32 = atomicLoad(&(atom_0[_S169 + u32(1)]));
        var _S171 : u32 = atomicAdd(&(atom_0[a_il_cursor_0()]), _S170);
        atomicStore(&(atom_0[_S169 + u32(4)]), _S171);
    }
    return;
}

fn il_tube_count_0( k_17 : u32)
{
    var b_32 : u32;
    var t_5 : vec2<f32>;
    var _S172 : bool = il_tube_0(k_17, &(b_32), &(t_5));
    if(_S172)
    {
        var _S173 : u32 = atomicAdd(&(atom_0[a_il_0(b_32) + u32(1)]), u32(1));
    }
    return;
}

fn il_begin_0( b_33 : u32)
{
    var _S174 : bool;
    if(b_33 >= (params_0.body_count_0))
    {
        _S174 = true;
    }
    else
    {
        var _S175 : bool = il_struck_0(b_33);
        _S174 = !_S175;
    }
    if(_S174)
    {
        return;
    }
    var contact_12 : vec3<f32>;
    var d_14 : vec3<f32>;
    var speed_10 : f32;
    il_path_2(b_33, &(contact_12), &(d_14), &(speed_10));
    var _S176 : u32 = il_entry_0(b_33);
    var _S177 : u32 = a_il_0(b_33);
    atomicStore(&(atom_0[_S177]), (bitcast<u32>((max(il_interval_0(_S176, contact_12, d_14, il_striker_0(b_33).radius_0).y, 0.0f)))));
    var i_3 : u32 = u32(1);
    loop
    {
        if(i_3 < u32(6))
        {
        }
        else
        {
            break;
        }
        atomicStore(&(atom_0[_S177 + i_3]), u32(0));
        i_3 = i_3 + u32(1);
    }
    return;
}

fn il_breaks_1( i_4 : u32)
{
    var cut_1 : bool;
    if(i_4 >= (params_0.bond_count_0))
    {
        cut_1 = true;
    }
    else
    {
        cut_1 = work_0[w_alive_0() + i_4] == u32(0);
    }
    if(cut_1)
    {
        return;
    }
    var bond_2 : vec4<u32> = bonds_0[i_4];
    var _S178 : u32 = bond_2.x;
    var b_34 : u32 = body_of_0(_S178);
    if(!il_struck_1(b_34))
    {
        return;
    }
    var _S179 : u32 = lp_body_0(b_34);
    var s0_2 : vec4<f32> = lp_0[_S179];
    var s1_2 : vec4<f32> = lp_0[_S179 + u32(1)];
    var outcome_5 : u32 = (bitcast<u32>((lp_0[_S179].w)));
    if(((outcome_5 & (u32(14)))) == u32(0))
    {
        return;
    }
    var contact_13 : vec3<f32>;
    var d_15 : vec3<f32>;
    var speed_11 : f32;
    il_path_3(b_34, &(contact_13), &(d_15), &(speed_11));
    var entry_5 : u32 = il_entry_1(b_34);
    var _S180 : f32 = max(il_striker_1(b_34).radius_0, 0.00100000004749745f);
    var h_4 : f32 = s0_2.x;
    var pa_1 : IlPlace_0 = il_place_0(_S178, entry_5, contact_13, d_15, _S180, h_4);
    var pb_1 : IlPlace_0 = il_place_0(bond_2.y, entry_5, contact_13, d_15, _S180, h_4);
    if((il_plug_0(outcome_5, _S180, h_4, pa_1)) != (il_plug_0(outcome_5, _S180, h_4, pb_1)))
    {
        cut_1 = true;
    }
    else
    {
        var _S181 : f32 = s1_2.y;
        cut_1 = (il_scab_0(outcome_5, _S180, h_4, _S181, pa_1)) != (il_scab_0(outcome_5, _S180, h_4, _S181, pb_1));
    }
    if(cut_1)
    {
        cut_1 = true;
    }
    else
    {
        cut_1 = il_crater_0(outcome_5, _S180, s1_2.x, s1_2.z, pa_1);
    }
    if(cut_1)
    {
        cut_1 = true;
    }
    else
    {
        cut_1 = il_crater_0(outcome_5, _S180, s1_2.x, s1_2.z, pb_1);
    }
    if(cut_1)
    {
        work_0[w_alive_0() + i_4] = u32(0);
        var _S182 : u32 = atomicOr(&(atom_0[a_dirty_0() + b_34]), u32(1));
        var _S183 : u32 = a_counters_0();
        var _S184 : u32 = atomicAdd(&(atom_0[_S183]), u32(1));
        var _S185 : u32 = atomicAdd(&(atom_0[_S183 + u32(1)]), u32(1));
        event_broken_0(i_4);
    }
    return;
}

fn il_carry_1( k_18 : u32)
{
    if(k_18 >= (params_0.chunk_count_0))
    {
        return;
    }
    var _S186 : u32 = w_carry_0() + k_18;
    var c_4 : u32 = work_0[_S186];
    if(work_0[_S186] == u32(0))
    {
        return;
    }
    work_0[_S186] = u32(0);
    var b0_1 : u32 = c_4 - u32(1);
    if(!il_struck_1(b0_1))
    {
        return;
    }
    var contact_14 : vec3<f32>;
    var d_16 : vec3<f32>;
    var speed_12 : f32;
    il_path_3(b0_1, &(contact_14), &(d_16), &(speed_12));
    var dr_1 : vec3<f32> = to_rubble_0(d_16);
    var sk_3 : IlStriker_0 = il_striker_1(b0_1);
    var plug_mass_1 : f32 = read64_0(a_il_0(b0_1) + u32(2), params_0.scale_m_0);
    var v_wall_1 : vec3<f32> = bodies_0[u32(7) * b0_1 + u32(3)].xyz;
    var _S187 : u32 = u32(7) * sk_3.body_0;
    var v_shot_1 : vec3<f32> = bodies_0[_S187 + u32(3)].xyz;
    var closing_1 : f32 = dot(v_shot_1 - v_wall_1, dr_1);
    var v_r_1 : f32 = sk_3.mass_0 * closing_1 / (sk_3.mass_0 + plug_mass_1);
    var _S188 : vec3<f32> = v_shot_1 + dr_1 * vec3<f32>((v_r_1 - closing_1));
    var _S189 : vec3<f32> = v_wall_1 + dr_1 * vec3<f32>(v_r_1);
    var _S190 : f32 = il_t_in_1(b0_1);
    var _S191 : vec3<f32> = bodies_0[_S187].xyz + dr_1 * vec3<f32>(((speed_12 - v_r_1) * clamp(_S190, 0.0f, params_0.dt_0)));
    var _S192 : u32 = body_of_0(k_18);
    var region_3 : u32 = u32(0);
    loop
    {
        if(region_3 < u32(2))
        {
        }
        else
        {
            break;
        }
        var s_at_2 : u32 = u32(7) * (sk_3.body_0 + region_3 * params_0.max_bodies_0);
        bodies_0[s_at_2].x = _S191.x;
        bodies_0[s_at_2].y = _S191.y;
        bodies_0[s_at_2].z = _S191.z;
        bodies_0[s_at_2 + u32(3)].x = _S188.x;
        bodies_0[s_at_2 + u32(3)].y = _S188.y;
        bodies_0[s_at_2 + u32(3)].z = _S188.z;
        bodies_0[u32(7) * (_S192 + region_3 * params_0.max_bodies_0) + u32(3)].x = _S189.x;
        bodies_0[u32(7) * (_S192 + region_3 * params_0.max_bodies_0) + u32(3)].y = _S189.y;
        bodies_0[u32(7) * (_S192 + region_3 * params_0.max_bodies_0) + u32(3)].z = _S189.z;
        region_3 = region_3 + u32(1);
    }
    return;
}

fn il_mark_1( k_19 : u32)
{
    if(k_19 >= (params_0.chunk_count_0))
    {
        return;
    }
    var b_35 : u32 = body_of_0(k_19);
    if(!il_struck_1(b_35))
    {
        return;
    }
    var _S193 : u32 = lp_body_0(b_35);
    var s0_3 : vec4<f32> = lp_0[_S193];
    var s1_3 : vec4<f32> = lp_0[_S193 + u32(1)];
    var outcome_6 : u32 = (bitcast<u32>((lp_0[_S193].w)));
    if(((outcome_6 & (u32(14)))) == u32(0))
    {
        return;
    }
    var contact_15 : vec3<f32>;
    var d_17 : vec3<f32>;
    var speed_13 : f32;
    il_path_3(b_35, &(contact_15), &(d_17), &(speed_13));
    var entry_6 : u32 = il_entry_1(b_35);
    var sk_4 : IlStriker_0 = il_striker_1(b_35);
    var _S194 : f32 = max(sk_4.radius_0, 0.00100000004749745f);
    var _S195 : f32 = s0_3.x;
    var p_11 : IlPlace_0 = il_place_0(k_19, entry_6, contact_15, d_17, _S194, _S195);
    var plug_2 : bool = il_plug_0(outcome_6, _S194, _S195, p_11);
    if((sk_4.launch_0) != u32(0))
    {
        var t_6 : vec2<f32> = il_interval_0(k_19, contact_15 - d_17 * vec3<f32>(sk_4.bound_0), d_17, sk_4.bound_0);
        var _S196 : f32 = t_6.x;
        var _S197 : f32 = t_6.y;
        var path_1 : bool;
        if(_S196 <= _S197)
        {
            path_1 = _S196 <= (_S195 + 2.0f * sk_4.bound_0);
        }
        else
        {
            path_1 = false;
        }
        if(path_1)
        {
            path_1 = _S197 >= 0.0f;
        }
        else
        {
            path_1 = false;
        }
        if(plug_2)
        {
            path_1 = true;
        }
        if(path_1)
        {
            path_1 = true;
        }
        else
        {
            path_1 = il_scab_0(outcome_6, _S194, _S195, s1_3.y, p_11);
        }
        if(path_1)
        {
            path_1 = true;
        }
        else
        {
            path_1 = il_crater_0(outcome_6, _S194, s1_3.x, s1_3.z, p_11);
        }
        if(path_1)
        {
            work_0[w_marks_0() + k_19] = sk_4.launch_0;
        }
    }
    if(plug_2)
    {
        work_0[w_carry_0() + k_19] = b_35 + u32(1);
        add64_0(a_il_0(b_35) + u32(2), chunks_0[u32(4) * k_19].w, params_0.scale_m_0);
    }
    return;
}

fn dirty_0( body_1 : u32) -> bool
{
    var _S198 : u32 = atomicLoad(&(atom_0[a_dirty_0() + body_1]));
    return _S198 != u32(0);
}

fn w_cs_list_0() -> u32
{
    return w_carry_0() + params_0.chunk_count_0;
}

fn w_cs_bodies_0() -> u32
{
    return w_cs_list_0() + params_0.chunk_count_0;
}

fn gi_record_0( b_36 : u32,  entry_7 : u32,  contact_16 : vec3<f32>,  d_18 : vec3<f32>,  v_9 : f32,  j_2 : f32,  tau_1 : f32,  local_0 : f32)
{
    var _S199 : bool = dirty_0(b_36);
    if(_S199)
    {
        return;
    }
    var _S200 : u32 = lp_body_0(b_36);
    lp_0[_S200 + u32(2)] = vec4<f32>(contact_16, 3.14159274101257324f * j_2 / (2.0f * max(tau_1, 9.99999971718068537e-10f)));
    lp_0[_S200 + u32(3)] = vec4<f32>(d_18, v_9);
    lp_0[_S200 + u32(4)] = vec4<f32>(local_0, 0.0f, 0.0f, 0.0f);
    lp_0[_S200 + u32(6)] = vec4<f32>(0.0f, 0.0f, tau_1, 0.0f);
    var _S201 : u32 = a_cs_0(b_36);
    atomicStore(&(atom_0[_S201 + u32(1)]), entry_7 + u32(1));
    var _S202 : u32 = atomicExchange(&(atom_0[_S201 + u32(8)]), u32(1));
    if(_S202 == u32(0))
    {
        var _S203 : u32 = w_cs_bodies_0();
        var _S204 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(18)]), u32(1));
        work_0[_S203 + _S204] = b_36;
    }
    return;
}

fn il_strike_1( b_37 : u32)
{
    var damage_1 : bool;
    if(b_37 >= (params_0.body_count_0))
    {
        damage_1 = true;
    }
    else
    {
        damage_1 = !il_struck_1(b_37);
    }
    if(damage_1)
    {
        return;
    }
    var t_in_6 : f32 = il_t_in_1(b_37);
    var entry_8 : u32 = il_entry_1(b_37);
    var contact_17 : vec3<f32>;
    var d_19 : vec3<f32>;
    var speed_14 : f32;
    il_path_3(b_37, &(contact_17), &(d_19), &(speed_14));
    var sk_5 : IlStriker_0 = il_striker_1(b_37);
    var _S205 : f32 = max(sk_5.radius_0, 0.00100000004749745f);
    if((sk_5.launch_0) != u32(0))
    {
        damage_1 = work_0[w_marks_0() + entry_8] == (sk_5.launch_0);
    }
    else
    {
        damage_1 = false;
    }
    if(damage_1)
    {
        var _S206 : u32 = lp_body_0(b_37);
        var _S207 : vec4<f32> = vec4<f32>(0.0f);
        lp_0[_S206] = _S207;
        lp_0[_S206 + u32(1)] = _S207;
        return;
    }
    var _S208 : u32 = atomicLoad(&(atom_0[a_il_0(b_37)]));
    var _S209 : f32 = max((bitcast<f32>((_S208))) - _S205, 9.99999997475242708e-07f);
    if(!(t_in_6 > 0.0f))
    {
        var _S210 : u32 = lp_body_0(b_37);
        lp_0[_S210] = vec4<f32>(_S209, 0.0f, 0.0f, 0.0f);
        lp_0[_S210 + u32(1)] = vec4<f32>(0.0f);
        return;
    }
    var o_3 : u32 = params_0.ext_chunks_0 + u32(4) * entry_8;
    var mat0_1 : vec4<f32> = ext_0[o_3 + u32(1)];
    var dm_1 : JointMaterial_0;
    var _S211 : vec4<f32> = vec4<f32>(0.0f);
    dm_1.strength_0 = _S211;
    dm_1.energy_0 = _S211;
    dm_1.dif_0 = ext_0[o_3 + u32(2)];
    var mat3_1 : vec4<f32> = ext_0[o_3 + u32(3)];
    var _S212 : f32 = mat3_1.x;
    dm_1.misc_0 = vec4<f32>(_S212, 0.0f, 0.0f, 0.0f);
    dm_1.kind_flags_0 = vec4<u32>(u32(0));
    var nu_1 : f32 = mat3_1.y;
    var e_target_1 : f32 = mat3_1.z / (1.0f - nu_1 * nu_1);
    var e_star_1 : f32 = 1.0f / (1.0f / sk_5.modulus_0 + 1.0f / e_target_1);
    var _S213 : f32 = max(speed_14, 0.00100000004749745f);
    var _S214 : f32 = sqrt(_S205);
    var h0_1 : f32 = pow(15.0f * sk_5.m_eff_0 * _S213 * _S213 / (16.0f * e_star_1 * _S214), 0.40000000596046448f);
    var t_c_1 : f32 = 2.94000005722045898f * h0_1 / _S213;
    var force_1 : f32 = 1.33333337306976318f * e_star_1 * _S214 * pow(h0_1, 1.5f);
    var a_6 : f32 = sqrt(_S205 * h0_1);
    var p0_1 : f32 = 3.0f * force_1 / (6.28318548202514648f * a_6 * a_6);
    var ring_1 : f32 = (1.0f - 2.0f * nu_1) * p0_1 / 3.0f;
    var k_20 : f32;
    if(_S212 > 0.0f)
    {
        k_20 = dif_factor_0(dm_1, _S213 / _S209);
    }
    else
    {
        k_20 = 1.0f;
    }
    var ft_1 : f32 = k_20 * mat0_1.y;
    var fc_1 : f32 = k_20 * mat0_1.z;
    var tau_2 : f32 = k_20 * mat0_1.w;
    if(p0_1 > fc_1)
    {
        damage_1 = true;
    }
    else
    {
        damage_1 = ring_1 > ft_1;
    }
    var _S215 : f32 = fc_1 * (3.14159274101257324f * _S205 * _S205);
    var _S216 : f32 = min(_S215 * _S209, 1.57079637050628662f * (2.0f * _S205 + _S209) * _S209 * _S209 * tau_2);
    var _S217 : f32 = 2.0f * _S216;
    var v_bl_1 : f32 = sqrt(_S217 / sk_5.m_eff_0);
    var perforate_1 : bool;
    if(damage_1)
    {
        perforate_1 = _S213 >= v_bl_1;
    }
    else
    {
        perforate_1 = false;
    }
    var r2_1 : f32 = _S205 + _S209;
    var _S218 : f32 = mat0_1.x;
    var plug_3 : f32 = _S218 * 3.14159274101257324f * _S209 / 3.0f * (_S205 * _S205 + _S205 * r2_1 + r2_1 * r2_1);
    var v_res_1 : f32;
    if(perforate_1)
    {
        v_res_1 = sk_5.mass_0 / (sk_5.mass_0 + plug_3) * sqrt(max(_S213 * _S213 - v_bl_1 * v_bl_1, 0.0f));
    }
    else
    {
        v_res_1 = 0.0f;
    }
    var spall_1 : bool;
    if(damage_1)
    {
        spall_1 = !perforate_1;
    }
    else
    {
        spall_1 = false;
    }
    var depth_2 : f32;
    if(spall_1)
    {
        depth_2 = min(0.5f * sk_5.m_eff_0 * _S213 * _S213 / _S215, _S209);
    }
    else
    {
        depth_2 = 0.0f;
    }
    var crater_1 : bool = depth_2 > a_6;
    var c_5 : f32 = sqrt(e_target_1 / _S218);
    var z_t_1 : f32 = _S218 * c_5;
    var rho_p_1 : f32 = sk_5.mass_0 / (4.18879032135009766f * _S205 * _S205 * _S205);
    var z_p_1 : f32 = rho_p_1 * sqrt(sk_5.modulus_0 / rho_p_1);
    var mean_pressure_1 : f32 = force_1 / (3.14159274101257324f * a_6 * a_6);
    var _S219 : f32 = min(min(z_t_1 * _S213 * z_p_1 / (z_p_1 + z_t_1), mean_pressure_1), fc_1);
    var source_radius_1 : f32;
    if(mean_pressure_1 > fc_1)
    {
        source_radius_1 = max(a_6, _S205);
    }
    else
    {
        source_radius_1 = a_6;
    }
    var pulse_1 : f32 = c_5 * t_c_1;
    var back_1 : f32 = _S219 * min(source_radius_1 / _S209, 1.0f) * min(2.0f * _S209 / pulse_1, 1.0f);
    if(damage_1)
    {
        spall_1 = !perforate_1;
    }
    else
    {
        spall_1 = false;
    }
    if(spall_1)
    {
        spall_1 = back_1 > ft_1;
    }
    else
    {
        spall_1 = false;
    }
    var scab_2 : f32;
    if(spall_1)
    {
        scab_2 = 0.5f * min(pulse_1, _S209);
    }
    else
    {
        scab_2 = 0.0f;
    }
    var region_4 : u32;
    if(damage_1)
    {
        region_4 = u32(1);
    }
    else
    {
        region_4 = u32(0);
    }
    var _S220 : u32;
    if(crater_1)
    {
        _S220 = u32(2);
    }
    else
    {
        _S220 = u32(0);
    }
    var _S221 : u32 = (region_4 | (_S220));
    if(spall_1)
    {
        region_4 = u32(4);
    }
    else
    {
        region_4 = u32(0);
    }
    var _S222 : u32 = (_S221 | (region_4));
    if(perforate_1)
    {
        region_4 = u32(8);
    }
    else
    {
        region_4 = u32(0);
    }
    var _S223 : u32 = lp_body_0(b_37);
    lp_0[_S223] = vec4<f32>(_S209, v_bl_1, v_res_1, (bitcast<f32>(((_S222 | (region_4))))));
    if(crater_1)
    {
        k_20 = depth_2;
    }
    else
    {
        k_20 = 0.0f;
    }
    lp_0[_S223 + u32(1)] = vec4<f32>(k_20, scab_2, a_6, _S216);
    if(perforate_1)
    {
        var _S224 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(14)]), u32(1));
    }
    else
    {
        if(spall_1)
        {
            var _S225 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(13)]), u32(1));
        }
        else
        {
            if(crater_1)
            {
                var _S226 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(12)]), u32(1));
            }
            else
            {
                var _S227 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(11)]), u32(1));
            }
        }
    }
    if(perforate_1)
    {
        if((params_0.fracture_work_0) != u32(0))
        {
            il_impulse_0(b_37, sk_5.body_0, sk_5.mass_0, contact_17, d_19, sk_5.m_eff_0 * (_S213 - sqrt(max(_S213 * _S213 - _S217 / sk_5.m_eff_0, 0.0f))));
        }
    }
    else
    {
        if(damage_1)
        {
            il_impulse_0(b_37, sk_5.body_0, sk_5.mass_0, contact_17, d_19, sk_5.m_eff_0 * _S213);
            var _S228 : vec3<f32> = to_rubble_0(d_19) * vec3<f32>((_S213 * clamp(t_in_6, 0.0f, params_0.dt_0)));
            region_4 = u32(0);
            loop
            {
                if(region_4 < u32(2))
                {
                }
                else
                {
                    break;
                }
                var _S229 : u32 = u32(7) * (sk_5.body_0 + region_4 * params_0.max_bodies_0);
                var _S230 : vec3<f32> = bodies_0[_S229].xyz + _S228;
                bodies_0[_S229].x = _S230.x;
                bodies_0[_S229].y = _S230.y;
                bodies_0[_S229].z = _S230.z;
                region_4 = region_4 + u32(1);
            }
        }
    }
    if((params_0.gi_mode_0) != u32(0))
    {
        if(damage_1)
        {
            damage_1 = true;
        }
        else
        {
            damage_1 = (params_0.cs_sweeps_0) == u32(0);
        }
    }
    else
    {
        damage_1 = false;
    }
    if(damage_1)
    {
        var _S231 : vec3<f32> = contact_17;
        var _S232 : vec3<f32> = d_19;
        if(perforate_1)
        {
            k_20 = sqrt(max(_S213 * _S213 - v_bl_1 * v_bl_1, 0.0f));
        }
        else
        {
            k_20 = 0.0f;
        }
        var _S233 : f32 = sk_5.m_eff_0 * (_S213 - k_20);
        if(perforate_1)
        {
            k_20 = _S209;
        }
        else
        {
            k_20 = depth_2;
        }
        gi_record_0(b_37, entry_8, _S231, _S232, _S213, _S233, max(t_c_1, 2.0f * k_20 / max(_S213 + v_res_1, 9.99999971718068537e-10f)), _S209);
    }
    return;
}

fn il_run_1( b_38 : u32,  i_5 : u32)
{
    var r_18 : u32;
    if(il_struck_1(b_38))
    {
        r_18 = u32(1);
    }
    else
    {
        r_18 = u32(0);
    }
    var _S234 : u32 = group_uniform_0(r_18, i_5);
    if(_S234 == u32(0))
    {
        return;
    }
    var _S235 : f32 = 0.00100000004749745f + 0.01999999955296516f * il_striker_1(b_38).radius_0;
    var _S236 : u32 = a_il_0(b_38);
    var _S237 : u32 = atomicLoad(&(atom_0[_S236 + u32(4)]));
    var count_1 : u32 = atomicLoad(&(atom_0[_S236 + u32(1)]));
    var _S238 : u32 = atomicLoad(&(atom_0[_S236]));
    var _S239 : f32 = group_uniform_float_0((bitcast<f32>((_S238))), i_5);
    var rounds_1 : u32 = group_uniform_0(count_1, i_5);
    var end_1 : f32 = _S239;
    r_18 = u32(0);
    loop
    {
        if(r_18 <= rounds_1)
        {
        }
        else
        {
            break;
        }
        var best_1 : f32 = end_1;
        var j_3 : u32 = i_5;
        loop
        {
            if(j_3 < count_1)
            {
            }
            else
            {
                break;
            }
            var at_10 : u32 = w_il_tube_0() + u32(2) * (_S237 + j_3);
            if((bitcast<f32>((work_0[at_10]))) <= (end_1 + _S235))
            {
                best_1 = max(best_1, (bitcast<f32>((work_0[at_10 + u32(1)]))));
            }
            j_3 = j_3 + u32(64);
        }
        g_il_best_0[i_5] = best_1;
        workgroupBarrier();
        var step_2 : u32 = u32(32);
        loop
        {
            if(step_2 > u32(0))
            {
            }
            else
            {
                break;
            }
            if(i_5 < step_2)
            {
                g_il_best_0[i_5] = max(g_il_best_0[i_5], g_il_best_0[i_5 + step_2]);
            }
            workgroupBarrier();
            step_2 = (step_2 >> (u32(1)));
        }
        var next_1 : f32 = group_uniform_float_0(g_il_best_0[i32(0)], i_5);
        workgroupBarrier();
        if(!(next_1 > end_1))
        {
            break;
        }
        var _S240 : u32 = r_18 + u32(1);
        end_1 = next_1;
        r_18 = _S240;
    }
    if(i_5 == u32(0))
    {
        atomicStore(&(atom_0[_S236]), (bitcast<u32>((end_1))));
        if(r_18 > rounds_1)
        {
            var _S241 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(256));
        }
    }
    return;
}

fn il_tube_collect_1( k_21 : u32)
{
    var b_39 : u32;
    var t_7 : vec2<f32>;
    var _S242 : bool = il_tube_1(k_21, &(b_39), &(t_7));
    if(!_S242)
    {
        return;
    }
    var _S243 : u32 = w_il_tube_0();
    var _S244 : u32 = atomicLoad(&(atom_0[a_il_0(b_39) + u32(4)]));
    var _S245 : u32 = atomicAdd(&(atom_0[a_il_0(b_39) + u32(5)]), u32(1));
    var at_11 : u32 = _S243 + u32(2) * (_S244 + _S245);
    work_0[at_11] = (bitcast<u32>((t_7.x)));
    work_0[at_11 + u32(1)] = (bitcast<u32>((t_7.y)));
    return;
}

fn il_tube_base_1( b_40 : u32)
{
    var _S246 : bool;
    if(b_40 < (params_0.body_count_0))
    {
        _S246 = il_struck_1(b_40);
    }
    else
    {
        _S246 = false;
    }
    if(_S246)
    {
        var _S247 : u32 = a_il_0(b_40);
        var _S248 : u32 = atomicLoad(&(atom_0[_S247 + u32(1)]));
        var _S249 : u32 = atomicAdd(&(atom_0[a_il_cursor_0()]), _S248);
        atomicStore(&(atom_0[_S247 + u32(4)]), _S249);
    }
    return;
}

fn il_tube_count_1( k_22 : u32)
{
    var b_41 : u32;
    var t_8 : vec2<f32>;
    var _S250 : bool = il_tube_1(k_22, &(b_41), &(t_8));
    if(_S250)
    {
        var _S251 : u32 = atomicAdd(&(atom_0[a_il_0(b_41) + u32(1)]), u32(1));
    }
    return;
}

fn struck_1( b_42 : u32,  shot_3 : ptr<function, u32>) -> bool
{
    var k_23 : u32 = u32(frames_0[strike_at_0(b_42)].w);
    (*shot_3) = k_23 - u32(1);
    return k_23 != u32(0);
}

fn il_begin_1( b_43 : u32)
{
    var _S252 : bool;
    if(b_43 >= (params_0.body_count_0))
    {
        _S252 = true;
    }
    else
    {
        _S252 = !il_struck_1(b_43);
    }
    if(_S252)
    {
        return;
    }
    var shot_4 : u32;
    var _S253 : bool = struck_1(b_43, &(shot_4));
    var _S254 : u32 = atomicLoad(&(atom_0[a_strike_0() + u32(9) * b_43 + u32(6)]));
    var _S255 : u32 = atomicLoad(&(atom_0[a_first_0(shot_4)]));
    if(_S254 != _S255)
    {
        frames_0[strike_at_0(b_43)][i32(3)] = 0.0f;
        return;
    }
    var contact_18 : vec3<f32>;
    var d_20 : vec3<f32>;
    var speed_15 : f32;
    il_path_3(b_43, &(contact_18), &(d_20), &(speed_15));
    var _S256 : u32 = il_entry_1(b_43);
    var _S257 : u32 = a_il_0(b_43);
    atomicStore(&(atom_0[_S257]), (bitcast<u32>((max(il_interval_0(_S256, contact_18, d_20, il_striker_1(b_43).radius_0).y, 0.0f)))));
    var i_6 : u32 = u32(1);
    loop
    {
        if(i_6 < u32(6))
        {
        }
        else
        {
            break;
        }
        atomicStore(&(atom_0[_S257 + i_6]), u32(0));
        i_6 = i_6 + u32(1);
    }
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_events_reset(@builtin(global_invocation_id) id_4 : vec3<u32>)
{
    var _S258 : u32 = a_counters_0();
    atomicStore(&(atom_0[_S258 + u32(20)]), u32(0));
    atomicStore(&(atom_0[_S258 + u32(21)]), u32(0));
    atomicStore(&(atom_0[_S258 + u32(22)]), u32(0));
    return;
}

fn live_0( c_6 : u32) -> bool
{
    var _S259 : bool;
    if(c_6 < (params_0.chunk_used_0))
    {
        _S259 = (body_of_0(c_6)) != u32(4294967295);
    }
    else
    {
        _S259 = false;
    }
    return _S259;
}

fn w_frame_0() -> u32
{
    return w_cs_rows_0() + u32(1);
}

fn frame_parity_0() -> u32
{
    return work_0[w_frame_0()];
}

fn l_vec_0() -> u32
{
    return params_0.chunk_count_0 + u32(6) * params_0.pool_cap_0;
}

fn structure_pose_2( slot_5 : u32,  b_44 : u32,  q_13 : ptr<function, Quat_0>,  origin_5 : ptr<function, vec3<f32>>)
{
    var _S260 : u32 = u32(2) * slot_5;
    var com_2 : vec3<f32> = frames_0[_S260].xyz;
    var _S261 : Quat_0 = normalized_0(quat_mul_0(rot_from_rubble_0(quat_of_0(bodies_0[b_44 + u32(1)])), conj_0(quat_of_0(frames_0[_S260 + u32(1)]))));
    (*q_13) = _S261;
    (*origin_5) = from_rubble_0(bodies_0[b_44].xyz) - rotate_0(_S261, com_2);
    return;
}

fn structure_pose_3( slot_6 : u32,  b_45 : u32,  q_14 : ptr<function, Quat_0>,  origin_6 : ptr<function, vec3<f32>>)
{
    var _S262 : u32 = u32(2) * slot_6;
    var com_3 : vec3<f32> = frames_0[_S262].xyz;
    var _S263 : Quat_0 = normalized_0(quat_mul_0(rot_from_rubble_0(quat_of_0(bodies_0[b_45 + u32(1)])), conj_0(quat_of_0(frames_0[_S262 + u32(1)]))));
    (*q_14) = _S263;
    (*origin_6) = from_rubble_0(bodies_0[b_45].xyz) - rotate_0(_S263, com_3);
    return;
}

fn structure_pose_4( slot_7 : u32,  b_46 : u32,  q_15 : ptr<function, Quat_0>,  origin_7 : ptr<function, vec3<f32>>)
{
    var _S264 : u32 = u32(2) * slot_7;
    var com_4 : vec3<f32> = frames_0[_S264].xyz;
    var _S265 : Quat_0 = normalized_0(quat_mul_0(rot_from_rubble_0(quat_of_0(bodies_0[b_46 + u32(1)])), conj_0(quat_of_0(frames_0[_S264 + u32(1)]))));
    (*q_15) = _S265;
    (*origin_7) = from_rubble_0(bodies_0[b_46].xyz) - rotate_0(_S265, com_4);
    return;
}

fn structure_pose_5( slot_8 : u32,  b_47 : u32,  q_16 : ptr<function, Quat_0>,  origin_8 : ptr<function, vec3<f32>>)
{
    var _S266 : u32 = u32(2) * slot_8;
    var com_5 : vec3<f32> = frames_0[_S266].xyz;
    var _S267 : Quat_0 = normalized_0(quat_mul_0(rot_from_rubble_0(quat_of_0(bodies_0[b_47 + u32(1)])), conj_0(quat_of_0(frames_0[_S266 + u32(1)]))));
    (*q_16) = _S267;
    (*origin_8) = from_rubble_0(bodies_0[b_47].xyz) - rotate_0(_S267, com_5);
    return;
}

fn l_pool_0( half_1 : u32) -> u32
{
    return params_0.chunk_count_0 + u32(3) * params_0.pool_cap_0 * half_1;
}

fn pulse_mean_0( start_0 : f32,  plateau_0 : f32,  plateau_time_0 : f32,  peak_0 : f32,  duration_0 : f32,  dt_1 : f32) -> f32
{
    var _S268 : f32 = start_0 + plateau_time_0;
    var sum_0 : f32 = plateau_0 * max(min(_S268, dt_1) - max(start_0, 0.0f), 0.0f);
    var _S269 : f32 = max(0.0f, _S268);
    var _S270 : f32 = min(dt_1, _S268 + duration_0);
    var _S271 : bool;
    if(_S270 > _S269)
    {
        _S271 = duration_0 > 0.0f;
    }
    else
    {
        _S271 = false;
    }
    var sum_1 : f32;
    if(_S271)
    {
        var w_2 : f32 = 3.14159274101257324f / duration_0;
        sum_1 = sum_0 + peak_0 / w_2 * (cos(w_2 * (_S269 - _S268)) - cos(w_2 * (_S270 - _S268)));
    }
    else
    {
        sum_1 = sum_0;
    }
    return sum_1 / dt_1;
}

fn hertz_duration_0( m_0 : f32,  r_19 : f32,  e_2 : f32,  v_10 : f32) -> f32
{
    return 2.86999988555908203f * pow(m_0 * m_0 / (r_19 * e_2 * e_2 * max(abs(v_10), 0.00100000004749745f)), 0.20000000298023224f);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_loads(@builtin(global_invocation_id) id_5 : vec3<u32>)
{
    var f_total_0 : vec3<f32>;
    var t_total_0 : vec3<f32>;
    var overflow_0 : bool;
    var overflow_1 : bool;
    var m_1 : f32;
    var p_12 : u32;
    var kept_0 : u32;
    var q3_0 : u32;
    var f_total_1 : vec3<f32>;
    var t_total_1 : vec3<f32>;
    var k_24 : u32 = id_5.x;
    if(!live_0(k_24))
    {
        return;
    }
    var from_0 : u32 = frame_parity_0();
    var to_0 : u32 = u32(1) - from_0;
    var _S272 : u32 = u32(4) * k_24;
    var _S273 : u32 = w_pulses_0() + _S272;
    var _S274 : u32 = _S273 + u32(2) * from_0;
    var off_0 : u32 = work_0[_S274];
    var carried_0 : u32 = work_0[_S274 + u32(1)];
    var mcount_0 : u32 = sort_0[params_0.chunk_count_0 + u32(1) + k_24];
    var first_0 : bool;
    if(work_0[_S274 + u32(1)] == u32(0))
    {
        first_0 = mcount_0 == u32(0);
    }
    else
    {
        first_0 = false;
    }
    if(first_0)
    {
        var _S275 : u32 = _S273 + u32(2) * to_0;
        work_0[_S275] = u32(0);
        work_0[_S275 + u32(1)] = u32(0);
        var _S276 : vec4<f32> = vec4<f32>(0.0f);
        loads_0[k_24] = _S276;
        if((params_0.load_model_0) == u32(1))
        {
            var _S277 : u32 = l_vec_0() + u32(2) * k_24;
            loads_0[_S277] = _S276;
            loads_0[_S277 + u32(1)] = _S276;
        }
        return;
    }
    var slot_9 : u32 = body_of_0(k_24);
    var b_48 : u32 = u32(7) * slot_9;
    var q_17 : Quat_0;
    var origin_9 : vec3<f32>;
    structure_pose_5(slot_9, b_48, &(q_17), &(origin_9));
    var c0_0 : vec4<f32> = chunks_0[_S272];
    var centre_0 : vec3<f32> = origin_9 + rotate_0(q_17, c0_0.xyz);
    var inv_mass_2 : f32 = bodies_0[b_48].w;
    var m_body_0 : f32;
    if(inv_mass_2 > 0.0f)
    {
        m_body_0 = 1.0f / inv_mass_2;
    }
    else
    {
        m_body_0 = float_bits_0(u32(2139095040));
    }
    var room_0 : u32 = carried_0 + mcount_0;
    var base_0 : u32;
    var room_1 : u32;
    if(room_0 != u32(0))
    {
        var _S278 : u32 = a_counters_0();
        var base_1 : u32 = atomicAdd(&(atom_0[_S278 + u32(5) + to_0]), room_0);
        if((base_1 + room_0) > (params_0.pool_cap_0))
        {
            var _S279 : u32 = atomicOr(&(atom_0[_S278 + u32(3)]), u32(8));
            if(base_1 < (params_0.pool_cap_0))
            {
                base_0 = params_0.pool_cap_0 - base_1;
            }
            else
            {
                base_0 = u32(0);
            }
        }
        else
        {
            base_0 = room_0;
        }
        var _S280 : u32 = base_0;
        base_0 = base_1;
        room_1 = _S280;
    }
    else
    {
        base_0 = u32(0);
        room_1 = room_0;
    }
    var _S281 : u32 = params_0.chunk_count_0;
    var _S282 : f32 = c0_0.w;
    var _S283 : vec4<f32> = chunks_0[_S272 + u32(3)];
    var _S284 : f32 = params_0.band_0;
    var _S285 : f32 = params_0.dt_0;
    var _S286 : bool = (params_0.impact_peak_0) != u32(0);
    var _S287 : u32 = l_pool_0(from_0) + u32(3) * off_0;
    var _S288 : u32 = l_pool_0(to_0) + u32(3) * base_0;
    loop
    {
        var _S289 : vec3<f32> = vec3<f32>(0.0f);
        var _S290 : u32 = sort_0[k_24];
        var _S291 : u32 = sort_0[_S281 + u32(1) + k_24];
        first_0 = true;
        var last_0 : u32 = u32(0);
        var step_3 : u32 = u32(0);
        f_total_0 = _S289;
        t_total_0 = _S289;
        loop
        {
            if(step_3 < _S291)
            {
            }
            else
            {
                break;
            }
            p_12 = u32(4294967295);
            kept_0 = u32(0);
            q3_0 = u32(0);
            loop
            {
                if(q3_0 < _S291)
                {
                }
                else
                {
                    break;
                }
                var key_1 : u32 = manifolds_0[_S290 + q3_0].ids_0.y + u32(1);
                if(first_0)
                {
                    overflow_0 = true;
                }
                else
                {
                    overflow_0 = key_1 > last_0;
                }
                if(overflow_0)
                {
                    if(p_12 == u32(4294967295))
                    {
                        overflow_1 = true;
                    }
                    else
                    {
                        overflow_1 = key_1 < kept_0;
                    }
                }
                else
                {
                    overflow_1 = false;
                }
                if(overflow_1)
                {
                    p_12 = q3_0;
                    kept_0 = key_1;
                }
                q3_0 = q3_0 + u32(1);
            }
            if(p_12 == u32(4294967295))
            {
                break;
            }
            var r_20 : Record_std430_0 = manifolds_0[_S290 + p_12];
            var _S292 : vec3<f32> = r_20.impulse_0.xyz;
            var j_4 : f32 = length(_S292);
            if(j_4 == 0.0f)
            {
                var _S293 : u32 = step_3 + u32(1);
                first_0 = false;
                last_0 = kept_0;
                step_3 = _S293;
                continue;
            }
            var m_other_0 : f32 = r_20.other_0.x;
            if(isinf_0(m_body_0))
            {
                if(isinf_0(m_other_0))
                {
                    m_1 = _S282;
                }
                else
                {
                    m_1 = m_other_0;
                }
            }
            else
            {
                if(isinf_0(m_other_0))
                {
                    m_1 = m_body_0;
                }
                else
                {
                    m_1 = m_body_0 * m_other_0 / (m_body_0 + m_other_0);
                }
            }
            var _S294 : f32 = min(j_4, 2.0f * m_1 * max(r_20.impulse_0.w - _S284, 0.0f));
            if(_S294 < j_4)
            {
                var f_1 : vec3<f32> = _S292 / vec3<f32>(j_4) * vec3<f32>(((j_4 - _S294) / _S285));
                var _S295 : vec3<f32> = t_total_0 + cross(r_20.point_0.xyz - centre_0, f_1);
                f_total_1 = f_total_0 + f_1;
                t_total_1 = _S295;
            }
            else
            {
                f_total_1 = f_total_0;
                t_total_1 = t_total_0;
            }
            f_total_0 = f_total_1;
            t_total_0 = t_total_1;
            var _S293 : u32 = step_3 + u32(1);
            first_0 = false;
            last_0 = kept_0;
            step_3 = _S293;
        }
        p_12 = u32(0);
        kept_0 = u32(0);
        loop
        {
            if(p_12 < carried_0)
            {
            }
            else
            {
                break;
            }
            var _S296 : u32 = _S287 + u32(3) * p_12;
            var a_7 : vec4<f32> = loads_0[_S296];
            var b_49 : vec4<f32> = loads_0[_S296 + u32(1)];
            var c_7 : vec4<f32> = loads_0[_S296 + u32(2)];
            var _S297 : f32 = loads_0[_S296 + u32(1)].w;
            var mean_0 : f32 = pulse_mean_0(loads_0[_S296].x, loads_0[_S296].y, loads_0[_S296].z, loads_0[_S296].w, _S297, _S285);
            if(mean_0 != 0.0f)
            {
                var f_2 : vec3<f32> = c_7.xyz * vec3<f32>(mean_0);
                var _S298 : vec3<f32> = t_total_0 + cross(b_49.xyz - centre_0, f_2);
                f_total_0 = f_total_0 + f_2;
                t_total_0 = _S298;
            }
            if((a_7.x + a_7.z + _S297) > _S285)
            {
                a_7[i32(0)] = a_7[i32(0)] - _S285;
                var _S299 : u32 = _S288 + u32(3) * kept_0;
                loads_0[_S299] = a_7;
                loads_0[_S299 + u32(1)] = b_49;
                loads_0[_S299 + u32(2)] = c_7;
                kept_0 = kept_0 + u32(1);
            }
            p_12 = p_12 + u32(1);
        }
        q3_0 = u32(0);
        overflow_0 = false;
        loop
        {
            if(q3_0 < _S291)
            {
            }
            else
            {
                break;
            }
            var r_21 : Record_std430_0 = manifolds_0[_S290 + q3_0];
            var _S300 : vec3<f32> = r_21.impulse_0.xyz;
            var j_5 : f32 = length(_S300);
            if(j_5 == 0.0f)
            {
                overflow_1 = overflow_0;
                q3_0 = q3_0 + u32(1);
                overflow_0 = overflow_1;
                continue;
            }
            var m_other_1 : f32 = r_21.other_0.x;
            if(isinf_0(m_body_0))
            {
                if(isinf_0(m_other_1))
                {
                    m_1 = _S282;
                }
                else
                {
                    m_1 = m_other_1;
                }
            }
            else
            {
                if(isinf_0(m_other_1))
                {
                    m_1 = m_body_0;
                }
                else
                {
                    m_1 = m_body_0 * m_other_1 / (m_body_0 + m_other_1);
                }
            }
            var _S301 : f32 = r_21.impulse_0.w;
            var _S302 : f32 = min(j_5, 2.0f * m_1 * max(_S301 - _S284, 0.0f));
            if(_S302 <= 0.0f)
            {
                overflow_1 = overflow_0;
                q3_0 = q3_0 + u32(1);
                overflow_0 = overflow_1;
                continue;
            }
            var _S303 : f32 = _S283.y;
            var duration_1 : f32 = hertz_duration_0(m_1, min(r_21.other_0.z, _S283.z), 1.0f / ((1.0f - _S303 * _S303) / _S283.x + 1.0f / r_21.other_0.y), _S301);
            var peak_1 : f32 = 3.14159274101257324f * _S302 / (2.0f * duration_1);
            var dir_0 : vec3<f32> = _S300 / vec3<f32>(j_5);
            var mean_1 : f32;
            if(_S286)
            {
                mean_1 = peak_1;
            }
            else
            {
                mean_1 = pulse_mean_0(0.0f, 0.0f, 0.0f, peak_1, duration_1, _S285);
            }
            if(mean_1 != 0.0f)
            {
                var f_3 : vec3<f32> = dir_0 * vec3<f32>(mean_1);
                var _S304 : vec3<f32> = t_total_0 + cross(r_21.point_0.xyz - centre_0, f_3);
                f_total_1 = f_total_0 + f_3;
                t_total_1 = _S304;
            }
            else
            {
                f_total_1 = f_total_0;
                t_total_1 = t_total_0;
            }
            var kept_1 : u32;
            if(duration_1 > _S285)
            {
                if(kept_0 < room_1)
                {
                    var _S305 : u32 = _S288 + u32(3) * kept_0;
                    loads_0[_S305] = vec4<f32>(- _S285, 0.0f, 0.0f, peak_1);
                    loads_0[_S305 + u32(1)] = vec4<f32>(r_21.point_0.xyz, duration_1);
                    loads_0[_S305 + u32(2)] = vec4<f32>(dir_0, 0.0f);
                    kept_1 = kept_0 + u32(1);
                    overflow_1 = overflow_0;
                }
                else
                {
                    kept_1 = kept_0;
                    overflow_1 = true;
                }
            }
            else
            {
                kept_1 = kept_0;
                overflow_1 = overflow_0;
            }
            f_total_0 = f_total_1;
            t_total_0 = t_total_1;
            kept_0 = kept_1;
            q3_0 = q3_0 + u32(1);
            overflow_0 = overflow_1;
        }
        break;
    }
    if(overflow_0)
    {
        var _S306 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(8));
    }
    var _S307 : u32 = _S273 + u32(2) * to_0;
    work_0[_S307] = base_0;
    work_0[_S307 + u32(1)] = kept_0;
    loads_0[k_24] = vec4<f32>(length(f_total_0), f_total_0);
    if((params_0.load_model_0) == u32(1))
    {
        var _S308 : u32 = l_vec_0() + u32(2) * k_24;
        loads_0[_S308] = vec4<f32>(f_total_0, 0.0f);
        loads_0[_S308 + u32(1)] = vec4<f32>(t_total_0, 0.0f);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_breaks(@builtin(global_invocation_id) id_6 : vec3<u32>)
{
    var i_7 : u32 = id_6.x;
    var _S309 : bool;
    if(i_7 >= (params_0.bond_used_0))
    {
        _S309 = true;
    }
    else
    {
        _S309 = work_0[w_alive_0() + i_7] == u32(0);
    }
    if(_S309)
    {
        return;
    }
    var bond_3 : vec4<u32> = bonds_0[i_7];
    var _S310 : u32 = bond_3.x;
    if((max(loads_0[_S310].x, loads_0[bond_3.y].x)) > (bitcast<f32>((bond_3.z))))
    {
        work_0[w_alive_0() + i_7] = u32(0);
        var _S311 : u32 = atomicOr(&(atom_0[a_dirty_0() + body_of_0(_S310)]), u32(1));
        var _S312 : u32 = a_counters_0();
        var _S313 : u32 = atomicAdd(&(atom_0[_S312]), u32(1));
        var _S314 : u32 = atomicAdd(&(atom_0[_S312 + u32(1)]), u32(1));
        event_broken_0(i_7);
    }
    return;
}

fn a_moved_0() -> u32
{
    return a_events_0() + params_0.ev_broken_cap_0;
}

fn a_view_0() -> u32
{
    return a_moved_0() + u32(2) * params_0.ev_moved_cap_0;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_stress_clear(@builtin(global_invocation_id) id_7 : vec3<u32>)
{
    var _S315 : u32 = id_7.x;
    if(_S315 < (params_0.chunk_count_0))
    {
        atomicStore(&(atom_0[a_view_0() + _S315]), u32(0));
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_stress_breaks(@builtin(global_invocation_id) id_8 : vec3<u32>)
{
    var i_8 : u32 = id_8.x;
    var _S316 : bool;
    if(i_8 >= (params_0.bond_used_0))
    {
        _S316 = true;
    }
    else
    {
        _S316 = work_0[w_alive_0() + i_8] == u32(0);
    }
    if(_S316)
    {
        return;
    }
    var bond_4 : vec4<u32> = bonds_0[i_8];
    var capacity_0 : f32 = (bitcast<f32>((bond_4.z)));
    if(capacity_0 <= 0.0f)
    {
        return;
    }
    var _S317 : u32 = bond_4.x;
    var _S318 : u32 = bond_4.y;
    var u_6 : u32 = (bitcast<u32>((max(max(loads_0[_S317].x, loads_0[_S318].x), 0.0f) / capacity_0)));
    var _S319 : u32 = a_view_0();
    var _S320 : u32 = atomicMax(&(atom_0[_S319 + _S317]), u_6);
    var _S321 : u32 = atomicMax(&(atom_0[_S319 + _S318]), u_6);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_host_breaks(@builtin(global_invocation_id) id_9 : vec3<u32>)
{
    var i_9 : u32 = id_9.x;
    var _S322 : u32 = w_host_breaks_0();
    if(i_9 >= work_0[_S322])
    {
        return;
    }
    var b_50 : u32 = work_0[_S322 + u32(1) + i_9];
    var _S323 : bool;
    if(work_0[_S322 + u32(1) + i_9] >= (params_0.bond_count_0))
    {
        _S323 = true;
    }
    else
    {
        _S323 = work_0[w_alive_0() + b_50] == u32(0);
    }
    if(_S323)
    {
        return;
    }
    work_0[w_alive_0() + b_50] = u32(0);
    var _S324 : u32 = atomicOr(&(atom_0[a_dirty_0() + body_of_0(bonds_0[b_50].x)]), u32(1));
    var _S325 : u32 = a_counters_0();
    var _S326 : u32 = atomicAdd(&(atom_0[_S325]), u32(1));
    var _S327 : u32 = atomicAdd(&(atom_0[_S325 + u32(1)]), u32(1));
    event_broken_0(b_50);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_frame_begin(@builtin(global_invocation_id) id_10 : vec3<u32>)
{
    var _S328 : u32 = w_frame_0();
    work_0[_S328] = u32(1) - work_0[_S328];
    var _S329 : u32 = _S328 + u32(1);
    work_0[_S329] = work_0[_S329] + u32(1);
    var _S330 : u32 = _S328 + u32(2);
    work_0[_S330] = work_0[_S330] + u32(1);
    return;
}

fn groups_of_0( n_3 : u32,  size_0 : u32) -> u32
{
    var _S331 : u32 = (n_3 + size_0 - u32(1)) / size_0;
    return _S331;
}

fn set_args_0( at_12 : u32,  x_4 : u32)
{
    var _S332 : u32 = u32(3) * at_12;
    args_0[_S332] = x_4;
    args_0[_S332 + u32(1)] = u32(1);
    args_0[_S332 + u32(2)] = u32(1);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_quiet(@builtin(global_invocation_id) id_11 : vec3<u32>)
{
    var _S333 : u32 = groups_of_0(params_0.chunk_used_0, u32(64));
    set_args_0(u32(17), _S333);
    var _S334 : u32 = groups_of_0(params_0.bond_used_0, u32(64));
    set_args_0(u32(18), _S334);
    var _S335 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(5) + frame_parity_0()]));
    var _S336 : i32;
    if(_S335 == u32(0))
    {
        _S336 = i32(1);
    }
    else
    {
        _S336 = i32(0);
    }
    args_0[u32(72)] = u32(_S336);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_gate(@builtin(global_invocation_id) id_12 : vec3<u32>)
{
    var _S337 : u32 = a_counters_0();
    var _S338 : u32 = atomicLoad(&(atom_0[_S337]));
    var run_0 : bool = _S338 != u32(0);
    atomicStore(&(atom_0[_S337]), u32(0));
    atomicStore(&(atom_0[_S337 + u32(5) + frame_parity_0()]), u32(0));
    if(run_0)
    {
        var _S339 : u32 = atomicAdd(&(atom_0[_S337 + u32(4)]), u32(1));
    }
    var _S340 : u32;
    if(run_0)
    {
        var _S341 : u32 = groups_of_0(params_0.chunk_used_0, u32(64));
        _S340 = _S341;
    }
    else
    {
        _S340 = u32(0);
    }
    set_args_0(u32(0), _S340);
    if(run_0)
    {
        var _S342 : u32 = groups_of_0(params_0.bond_used_0, u32(64));
        _S340 = _S342;
    }
    else
    {
        _S340 = u32(0);
    }
    set_args_0(u32(1), _S340);
    if(run_0)
    {
        var _S343 : u32 = groups_of_0(params_0.body_count_0, u32(64));
        _S340 = _S343;
    }
    else
    {
        _S340 = u32(0);
    }
    set_args_0(u32(2), _S340);
    if(run_0)
    {
        var _S344 : u32 = groups_of_0(params_0.chunk_used_0, u32(1024));
        _S340 = _S344;
    }
    else
    {
        _S340 = u32(0);
    }
    set_args_0(u32(3), _S340);
    if(run_0)
    {
        var _S345 : u32 = groups_of_0(params_0.body_count_0, u32(1024));
        _S340 = _S345;
    }
    else
    {
        _S340 = u32(0);
    }
    set_args_0(u32(4), _S340);
    var _S346 : i32;
    if(run_0)
    {
        _S346 = i32(1);
    }
    else
    {
        _S346 = i32(0);
    }
    set_args_0(u32(5), u32(_S346));
    return;
}

fn a_parent_0() -> u32
{
    return u32(0);
}

fn a_count_0() -> u32
{
    return params_0.chunk_count_0;
}

fn a_anchor_0() -> u32
{
    return u32(2) * params_0.chunk_count_0;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_uf_init(@builtin(global_invocation_id) id_13 : vec3<u32>)
{
    var c_8 : u32 = id_13.x;
    var _S347 : bool;
    if(!live_0(c_8))
    {
        _S347 = true;
    }
    else
    {
        var _S348 : bool = dirty_0(body_of_0(c_8));
        _S347 = !_S348;
    }
    if(_S347)
    {
        return;
    }
    atomicStore(&(atom_0[a_parent_0() + c_8]), c_8);
    atomicStore(&(atom_0[a_count_0() + c_8]), u32(0));
    atomicStore(&(atom_0[a_anchor_0() + c_8]), u32(0));
    var w_3 : u32 = u32(0);
    loop
    {
        if(w_3 < u32(20))
        {
        }
        else
        {
            break;
        }
        atomicStore(&(atom_0[a_sums_0() + u32(20) * c_8 + w_3]), u32(0));
        w_3 = w_3 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_body_init(@builtin(global_invocation_id) id_14 : vec3<u32>)
{
    var s_7 : u32 = id_14.x;
    var _S349 : bool;
    if(s_7 >= (params_0.body_count_0))
    {
        _S349 = true;
    }
    else
    {
        var _S350 : bool = dirty_0(s_7);
        _S349 = !_S350;
    }
    if(_S349)
    {
        return;
    }
    atomicStore(&(atom_0[a_best_count_0() + s_7]), u32(0));
    atomicStore(&(atom_0[a_best_root_0() + s_7]), u32(4294967295));
    return;
}

fn find_0( x_5 : u32) -> u32
{
    var _S351 : u32 = a_parent_0();
    var _S352 : u32 = atomicLoad(&(atom_0[_S351 + x_5]));
    var p_13 : u32 = _S352;
    var _S353 : u32 = x_5;
    var guard_0 : u32 = u32(0);
    loop
    {
        var _S354 : bool;
        if(guard_0 < u32(1048576))
        {
            _S354 = p_13 != _S353;
        }
        else
        {
            _S354 = false;
        }
        if(_S354)
        {
        }
        else
        {
            break;
        }
        var gp_0 : u32 = atomicLoad(&(atom_0[_S351 + p_13]));
        if(gp_0 != p_13)
        {
            var _S355 : u32 = atomicCompareExchangeWeak(&(atom_0[_S351 + _S353]), p_13, gp_0).old_value;
        }
        var _S356 : u32 = guard_0 + u32(1);
        _S353 = p_13;
        p_13 = gp_0;
        guard_0 = _S356;
    }
    if(p_13 != _S353)
    {
        var _S357 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(4));
    }
    return _S353;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_uf_union(@builtin(global_invocation_id) id_15 : vec3<u32>)
{
    var i_10 : u32 = id_15.x;
    var _S358 : bool;
    if(i_10 >= (params_0.bond_used_0))
    {
        _S358 = true;
    }
    else
    {
        _S358 = work_0[w_alive_0() + i_10] == u32(0);
    }
    if(_S358)
    {
        return;
    }
    var bond_5 : vec4<u32> = bonds_0[i_10];
    var _S359 : u32 = bond_5.x;
    var _S360 : bool = dirty_0(body_of_0(_S359));
    if(!_S360)
    {
        return;
    }
    var _S361 : u32 = bond_5.y;
    var a_8 : u32 = _S359;
    var b_51 : u32 = _S361;
    var guard_1 : u32 = u32(0);
    loop
    {
        if(guard_1 < u32(4096))
        {
        }
        else
        {
            break;
        }
        var ra_0 : u32 = find_0(a_8);
        var rb_0 : u32 = find_0(b_51);
        if(ra_0 == rb_0)
        {
            return;
        }
        var _S362 : u32 = max(ra_0, rb_0);
        var _S363 : u32 = min(ra_0, rb_0);
        var was_0 : u32 = atomicCompareExchangeWeak(&(atom_0[a_parent_0() + _S362]), _S362, _S363).old_value;
        if(was_0 == _S362)
        {
            return;
        }
        var _S364 : u32 = guard_1 + u32(1);
        a_8 = _S362;
        b_51 = _S363;
        guard_1 = _S364;
    }
    var _S365 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(4));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_uf_flatten(@builtin(global_invocation_id) id_16 : vec3<u32>)
{
    var c_9 : u32 = id_16.x;
    var _S366 : bool;
    if(!live_0(c_9))
    {
        _S366 = true;
    }
    else
    {
        var _S367 : bool = dirty_0(body_of_0(c_9));
        _S366 = !_S367;
    }
    if(_S366)
    {
        return;
    }
    var r_22 : u32 = find_0(c_9);
    work_0[w_label_0() + c_9] = r_22;
    var _S368 : u32 = atomicAdd(&(atom_0[a_count_0() + r_22]), u32(1));
    if(((info_0[c_9] & (u32(1)))) != u32(0))
    {
        var _S369 : u32 = atomicOr(&(atom_0[a_anchor_0() + r_22]), u32(1));
    }
    var _S370 : u32 = u32(4) * c_9;
    var c0_1 : vec4<f32> = chunks_0[_S370];
    var c1_0 : vec4<f32> = chunks_0[_S370 + u32(1)];
    var c2_0 : vec4<f32> = chunks_0[_S370 + u32(2)];
    var m_2 : f32 = c0_1.w;
    var d_21 : vec3<f32> = c0_1.xyz - chunks_0[u32(4) * r_22].xyz;
    var dd_0 : f32 = dot(d_21, d_21);
    var at_13 : u32 = a_sums_0() + u32(20) * r_22;
    add64_0(at_13, m_2, params_0.scale_m_0);
    var _S371 : f32 = d_21.x;
    var _S372 : f32 = m_2 * _S371;
    add64_0(at_13 + u32(2), _S372, params_0.scale_s_0);
    var _S373 : f32 = d_21.y;
    var _S374 : f32 = m_2 * _S373;
    add64_0(at_13 + u32(4), _S374, params_0.scale_s_0);
    var _S375 : f32 = d_21.z;
    add64_0(at_13 + u32(6), m_2 * _S375, params_0.scale_s_0);
    add64_0(at_13 + u32(8), c1_0.x + m_2 * (dd_0 - _S371 * _S371), params_0.scale_j_0);
    add64_0(at_13 + u32(10), c1_0.y + m_2 * (dd_0 - _S373 * _S373), params_0.scale_j_0);
    add64_0(at_13 + u32(12), c1_0.z + m_2 * (dd_0 - _S375 * _S375), params_0.scale_j_0);
    add64_0(at_13 + u32(14), c1_0.w - _S372 * _S373, params_0.scale_j_0);
    add64_0(at_13 + u32(16), c2_0.x - _S372 * _S375, params_0.scale_j_0);
    add64_0(at_13 + u32(18), c2_0.y - _S374 * _S375, params_0.scale_j_0);
    return;
}

fn is_root_0( c_10 : u32) -> bool
{
    var _S376 : bool;
    if(live_0(c_10))
    {
        var _S377 : bool = dirty_0(body_of_0(c_10));
        _S376 = _S377;
    }
    else
    {
        _S376 = false;
    }
    if(_S376)
    {
        _S376 = work_0[w_label_0() + c_10] == c_10;
    }
    else
    {
        _S376 = false;
    }
    return _S376;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_best_count(@builtin(global_invocation_id) id_17 : vec3<u32>)
{
    var c_11 : u32 = id_17.x;
    var _S378 : bool = is_root_0(c_11);
    if(!_S378)
    {
        return;
    }
    var _S379 : u32 = atomicLoad(&(atom_0[a_count_0() + c_11]));
    var _S380 : u32 = atomicMax(&(atom_0[a_best_count_0() + body_of_0(c_11)]), _S379);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_best_root(@builtin(global_invocation_id) id_18 : vec3<u32>)
{
    var c_12 : u32 = id_18.x;
    var _S381 : bool = is_root_0(c_12);
    if(!_S381)
    {
        return;
    }
    var s_8 : u32 = body_of_0(c_12);
    var _S382 : u32 = atomicLoad(&(atom_0[a_count_0() + c_12]));
    var _S383 : u32 = atomicLoad(&(atom_0[a_best_count_0() + s_8]));
    if(_S382 == _S383)
    {
        var _S384 : u32 = atomicMin(&(atom_0[a_best_root_0() + s_8]), c_12);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_mark(@builtin(global_invocation_id) id_19 : vec3<u32>)
{
    var c_13 : u32 = id_19.x;
    if(c_13 >= (params_0.chunk_used_0))
    {
        return;
    }
    var _S385 : bool = is_root_0(c_13);
    var _S386 : bool;
    if(_S385)
    {
        var _S387 : u32 = atomicLoad(&(atom_0[a_best_root_0() + body_of_0(c_13)]));
        _S386 = _S387 != c_13;
    }
    else
    {
        _S386 = false;
    }
    var _S388 : u32;
    if(_S386)
    {
        _S388 = u32(1);
    }
    else
    {
        _S388 = u32(0);
    }
    work_0[w_new_0() + c_13] = _S388;
    return;
}

var<workgroup> g_scan_0 : array<u32, i32(1024)>;

@compute
@workgroup_size(256, 1, 1)
fn fr_scan_blocks(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_id) thread_2 : vec3<u32>)
{
    var step_4 : u32;
    var add_0 : u32;
    var t_9 : u32 = thread_2.x;
    var _S389 : u32 = group_0.x;
    var _S390 : u32 = u32(1024) * _S389 + u32(4) * t_9;
    var v_11 : array<u32, i32(4)>;
    var j_6 : u32 = u32(0);
    var sum_2 : u32 = u32(0);
    loop
    {
        if(j_6 < u32(4))
        {
        }
        else
        {
            break;
        }
        if((_S390 + j_6) < (scan_0.n_0))
        {
            step_4 = work_0[scan_0.in_base_0 + _S390 + j_6];
        }
        else
        {
            step_4 = u32(0);
        }
        v_11[j_6] = step_4;
        var sum_3 : u32 = sum_2 + step_4;
        j_6 = j_6 + u32(1);
        sum_2 = sum_3;
    }
    g_scan_0[t_9] = sum_2;
    workgroupBarrier();
    step_4 = u32(1);
    loop
    {
        if(step_4 < u32(256))
        {
        }
        else
        {
            break;
        }
        if(t_9 >= step_4)
        {
            add_0 = g_scan_0[t_9 - step_4];
        }
        else
        {
            add_0 = u32(0);
        }
        workgroupBarrier();
        g_scan_0[t_9] = g_scan_0[t_9] + add_0;
        workgroupBarrier();
        step_4 = (step_4 << (u32(1)));
    }
    var _S391 : u32 = g_scan_0[t_9] - sum_2;
    j_6 = u32(0);
    add_0 = _S391;
    loop
    {
        if(j_6 < u32(4))
        {
        }
        else
        {
            break;
        }
        if((_S390 + j_6) < (scan_0.n_0))
        {
            work_0[scan_0.out_base_0 + _S390 + j_6] = add_0;
        }
        var run_1 : u32 = add_0 + v_11[j_6];
        j_6 = j_6 + u32(1);
        add_0 = run_1;
    }
    if(t_9 == u32(255))
    {
        work_0[scan_0.block_base_0 + _S389] = g_scan_0[i32(255)];
    }
    return;
}

@compute
@workgroup_size(1024, 1, 1)
fn fr_scan_top(@builtin(local_invocation_id) thread_3 : vec3<u32>)
{
    var t_10 : u32 = thread_3.x;
    var blocks_0 : u32 = (scan_0.n_0 + u32(1023)) / u32(1024);
    var _S392 : bool = t_10 < blocks_0;
    var v_12 : u32;
    if(_S392)
    {
        v_12 = work_0[scan_0.block_base_0 + t_10];
    }
    else
    {
        v_12 = u32(0);
    }
    g_scan_0[t_10] = v_12;
    workgroupBarrier();
    var step_5 : u32 = u32(1);
    loop
    {
        if(step_5 < u32(1024))
        {
        }
        else
        {
            break;
        }
        var add_1 : u32;
        if(t_10 >= step_5)
        {
            add_1 = g_scan_0[t_10 - step_5];
        }
        else
        {
            add_1 = u32(0);
        }
        workgroupBarrier();
        g_scan_0[t_10] = g_scan_0[t_10] + add_1;
        workgroupBarrier();
        step_5 = (step_5 << (u32(1)));
    }
    if(_S392)
    {
        work_0[scan_0.block_base_0 + t_10] = g_scan_0[t_10] - v_12;
    }
    if(t_10 == u32(1023))
    {
        work_0[scan_0.block_base_0 + blocks_0] = g_scan_0[i32(1023)];
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_scan_add(@builtin(global_invocation_id) id_20 : vec3<u32>)
{
    var i_11 : u32 = id_20.x;
    if(i_11 >= (scan_0.n_0))
    {
        return;
    }
    work_0[scan_0.out_base_0 + i_11] = work_0[scan_0.out_base_0 + i_11] + work_0[scan_0.block_base_0 + i_11 / u32(1024)];
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_freelist(@builtin(global_invocation_id) id_21 : vec3<u32>)
{
    var s_9 : u32 = id_21.x;
    var _S393 : bool;
    if(s_9 >= (params_0.body_count_0))
    {
        _S393 = true;
    }
    else
    {
        _S393 = work_0[w_free_0() + s_9] == u32(0);
    }
    if(_S393)
    {
        return;
    }
    work_0[w_free_list_0() + work_0[w_free_rank_0() + s_9]] = s_9;
    return;
}

fn scan_new_blocks_0() -> u32
{
    return w_free_list_0() + params_0.body_count_0;
}

fn scan_free_blocks_0() -> u32
{
    return scan_new_blocks_0() + u32(1025);
}

fn free_total_0() -> u32
{
    return work_0[scan_free_blocks_0() + (params_0.body_count_0 + u32(1023)) / u32(1024)];
}

@compute
@workgroup_size(64, 1, 1)
fn fr_assign(@builtin(global_invocation_id) id_22 : vec3<u32>)
{
    var c_14 : u32 = id_22.x;
    var _S394 : bool = is_root_0(c_14);
    if(!_S394)
    {
        return;
    }
    var s_10 : u32 = body_of_0(c_14);
    var _S395 : u32 = atomicLoad(&(atom_0[a_best_root_0() + s_10]));
    var slot_10 : u32;
    if(_S395 != c_14)
    {
        var k_25 : u32 = work_0[w_rank_0() + c_14];
        if(work_0[w_rank_0() + c_14] < (free_total_0()))
        {
            var slot_11 : u32 = work_0[w_free_list_0() + k_25];
            work_0[w_free_0() + work_0[w_free_list_0() + k_25]] = u32(0);
            var _S396 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(2)]), u32(1));
            slot_10 = slot_11;
        }
        else
        {
            var _S397 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(1));
            slot_10 = s_10;
        }
    }
    else
    {
        slot_10 = s_10;
    }
    work_0[w_slot_0() + c_14] = slot_10;
    return;
}

fn quat_from_columns_0( c0_2 : vec3<f32>,  c1_1 : vec3<f32>,  c2_1 : vec3<f32>) -> Quat_0
{
    var m00_0 : f32 = c0_2.x;
    var m01_0 : f32 = c0_2.y;
    var m02_0 : f32 = c0_2.z;
    var m10_0 : f32 = c1_1.x;
    var m11_0 : f32 = c1_1.y;
    var m12_0 : f32 = c1_1.z;
    var m20_0 : f32 = c2_1.x;
    var m21_0 : f32 = c2_1.y;
    var m22_0 : f32 = c2_1.z;
    var q_18 : Quat_0;
    if(m22_0 <= 0.0f)
    {
        var dif10_0 : f32 = m11_0 - m00_0;
        var omm22_0 : f32 = 1.0f - m22_0;
        if(dif10_0 <= 0.0f)
        {
            var f_4 : f32 = omm22_0 - dif10_0;
            var inv_0 : f32 = 0.5f / sqrt(f_4);
            q_18.x_0 = f_4 * inv_0;
            q_18.y_0 = (m01_0 + m10_0) * inv_0;
            q_18.z_0 = (m02_0 + m20_0) * inv_0;
            q_18.w_0 = (m12_0 - m21_0) * inv_0;
        }
        else
        {
            var f_5 : f32 = omm22_0 + dif10_0;
            var inv_1 : f32 = 0.5f / sqrt(f_5);
            q_18.x_0 = (m01_0 + m10_0) * inv_1;
            q_18.y_0 = f_5 * inv_1;
            q_18.z_0 = (m12_0 + m21_0) * inv_1;
            q_18.w_0 = (m20_0 - m02_0) * inv_1;
        }
    }
    else
    {
        var sum10_0 : f32 = m11_0 + m00_0;
        var opm22_0 : f32 = 1.0f + m22_0;
        if(sum10_0 <= 0.0f)
        {
            var f_6 : f32 = opm22_0 - sum10_0;
            var inv_2 : f32 = 0.5f / sqrt(f_6);
            q_18.x_0 = (m02_0 + m20_0) * inv_2;
            q_18.y_0 = (m12_0 + m21_0) * inv_2;
            q_18.z_0 = f_6 * inv_2;
            q_18.w_0 = (m01_0 - m10_0) * inv_2;
        }
        else
        {
            var f_7 : f32 = opm22_0 + sum10_0;
            var inv_3 : f32 = 0.5f / sqrt(f_7);
            q_18.x_0 = (m12_0 - m21_0) * inv_3;
            q_18.y_0 = (m20_0 - m02_0) * inv_3;
            q_18.z_0 = (m01_0 - m10_0) * inv_3;
            q_18.w_0 = f_7 * inv_3;
        }
    }
    return q_18;
}

fn principal_axes_0( r0_0 : vec3<f32>,  r1_2 : vec3<f32>,  r2_2 : vec3<f32>,  rot_0 : ptr<function, Quat_0>,  moments_0 : ptr<function, vec3<f32>>)
{
    var _S398 : array<f32, i32(3)> = array<f32, i32(3)>( r0_0.x, r0_0.y, r0_0.z );
    var _S399 : array<f32, i32(3)> = array<f32, i32(3)>( r1_2.x, r1_2.y, r1_2.z );
    var _S400 : array<f32, i32(3)> = array<f32, i32(3)>( r2_2.x, r2_2.y, r2_2.z );
    var a_9 : array<array<f32, i32(3)>, i32(3)>;
    a_9[i32(0)] = _S398;
    a_9[i32(1)] = _S399;
    a_9[i32(2)] = _S400;
    var _S401 : array<f32, i32(3)> = array<f32, i32(3)>( 1.0f, 0.0f, 0.0f );
    var _S402 : array<f32, i32(3)> = array<f32, i32(3)>( 0.0f, 1.0f, 0.0f );
    var _S403 : array<f32, i32(3)> = array<f32, i32(3)>( 0.0f, 0.0f, 1.0f );
    var v_13 : array<array<f32, i32(3)>, i32(3)>;
    v_13[i32(0)] = _S401;
    v_13[i32(1)] = _S402;
    v_13[i32(2)] = _S403;
    var it_0 : u32 = u32(0);
    loop
    {
        if(it_0 < u32(32))
        {
        }
        else
        {
            break;
        }
        var q_19 : u32;
        if((abs(a_9[i32(0)][i32(2)])) > (abs(a_9[u32(0)][u32(1)])))
        {
            q_19 = u32(2);
        }
        else
        {
            q_19 = u32(1);
        }
        var p_14 : u32;
        var q_20 : u32;
        if((abs(a_9[i32(1)][i32(2)])) > (abs(a_9[u32(0)][q_19])))
        {
            p_14 = u32(1);
            q_20 = u32(2);
        }
        else
        {
            p_14 = u32(0);
            q_20 = q_19;
        }
        if((abs(a_9[p_14][q_20])) <= (9.99999982451670044e-15f * max(max(abs(a_9[i32(0)][i32(0)]), abs(a_9[i32(1)][i32(1)])), max(abs(a_9[i32(2)][i32(2)]), 1.00000000317107685e-30f))))
        {
            break;
        }
        var theta_0 : f32 = 0.5f * atan2(2.0f * a_9[p_14][q_20], a_9[q_20][q_20] - a_9[p_14][p_14]);
        var s_11 : f32 = sin(theta_0);
        var c_15 : f32 = cos(theta_0);
        var app_0 : f32 = a_9[p_14][p_14];
        var aqq_0 : f32 = a_9[q_20][q_20];
        var apq_0 : f32 = a_9[p_14][q_20];
        var k_26 : u32 = u32(0);
        loop
        {
            if(k_26 < u32(3))
            {
            }
            else
            {
                break;
            }
            var _S404 : bool;
            if(k_26 != p_14)
            {
                _S404 = k_26 != q_20;
            }
            else
            {
                _S404 = false;
            }
            if(_S404)
            {
                var kp_0 : f32 = a_9[k_26][p_14];
                var kq_0 : f32 = a_9[k_26][q_20];
                var _S405 : f32 = c_15 * a_9[k_26][p_14] - s_11 * a_9[k_26][q_20];
                a_9[k_26][p_14] = _S405;
                a_9[p_14][k_26] = _S405;
                var _S406 : f32 = s_11 * kp_0 + c_15 * kq_0;
                a_9[k_26][q_20] = _S406;
                a_9[q_20][k_26] = _S406;
            }
            k_26 = k_26 + u32(1);
        }
        var _S407 : f32 = c_15 * c_15;
        var _S408 : f32 = 2.0f * s_11 * c_15 * apq_0;
        var _S409 : f32 = s_11 * s_11;
        a_9[p_14][p_14] = _S407 * app_0 - _S408 + _S409 * aqq_0;
        a_9[q_20][q_20] = _S409 * app_0 + _S408 + _S407 * aqq_0;
        a_9[p_14][q_20] = 0.0f;
        a_9[q_20][p_14] = 0.0f;
        var row_1 : u32 = u32(0);
        loop
        {
            if(row_1 < u32(3))
            {
            }
            else
            {
                break;
            }
            var kp_1 : f32 = v_13[row_1][p_14];
            var kq_1 : f32 = v_13[row_1][q_20];
            v_13[row_1][p_14] = c_15 * v_13[row_1][p_14] - s_11 * v_13[row_1][q_20];
            v_13[row_1][q_20] = s_11 * kp_1 + c_15 * kq_1;
            row_1 = row_1 + u32(1);
        }
        it_0 = it_0 + u32(1);
    }
    var x_6 : vec3<f32> = vec3<f32>(v_13[i32(0)][i32(0)], v_13[i32(1)][i32(0)], v_13[i32(2)][i32(0)]);
    var y_1 : vec3<f32> = vec3<f32>(v_13[i32(0)][i32(1)], v_13[i32(1)][i32(1)], v_13[i32(2)][i32(1)]);
    var z_1 : vec3<f32> = vec3<f32>(v_13[i32(0)][i32(2)], v_13[i32(1)][i32(2)], v_13[i32(2)][i32(2)]);
    var z_2 : vec3<f32>;
    if((dot(cross(x_6, y_1), z_1)) < 0.0f)
    {
        z_2 = (vec3<f32>(0) - z_1);
    }
    else
    {
        z_2 = z_1;
    }
    (*rot_0) = normalized_0(quat_from_columns_0(x_6, y_1, z_2));
    (*moments_0) = vec3<f32>(a_9[i32(0)][i32(0)], a_9[i32(1)][i32(1)], a_9[i32(2)][i32(2)]);
    return;
}

fn rot_to_rubble_0( q_21 : Quat_0) -> Quat_0
{
    var axes_1 : Quat_0;
    axes_1.w_0 = 0.70710676908493042f;
    axes_1.x_0 = -0.70710676908493042f;
    axes_1.y_0 = 0.0f;
    axes_1.z_0 = 0.0f;
    return normalized_0(quat_mul_0(axes_1, q_21));
}

fn stage_0( c_16 : u32) -> u32
{
    return u32(2) * params_0.body_count_0 + u32(9) * c_16;
}

fn quat_vec_0( q_22 : Quat_0) -> vec4<f32>
{
    return vec4<f32>(q_22.x_0, q_22.y_0, q_22.z_0, q_22.w_0);
}

fn frame_step_0() -> u32
{
    return work_0[w_frame_0() + u32(1)];
}

@compute
@workgroup_size(64, 1, 1)
fn fr_piece(@builtin(global_invocation_id) id_23 : vec3<u32>)
{
    var c_17 : u32 = id_23.x;
    var _S410 : bool = is_root_0(c_17);
    if(!_S410)
    {
        return;
    }
    var parent_0 : u32 = body_of_0(c_17);
    var pb_2 : u32 = u32(7) * parent_0;
    var at_14 : u32 = a_sums_0() + u32(20) * c_17;
    var mass_1 : f32 = read64_0(at_14, params_0.scale_m_0);
    var _S411 : f32 = read64_0(at_14 + u32(2), params_0.scale_s_0);
    var _S412 : f32 = read64_0(at_14 + u32(4), params_0.scale_s_0);
    var _S413 : f32 = read64_0(at_14 + u32(6), params_0.scale_s_0);
    var d_22 : vec3<f32> = vec3<f32>(_S411, _S412, _S413) / vec3<f32>(max(mass_1, 1.00000000317107685e-30f));
    var jxx_0 : f32 = read64_0(at_14 + u32(8), params_0.scale_j_0);
    var jyy_0 : f32 = read64_0(at_14 + u32(10), params_0.scale_j_0);
    var jzz_0 : f32 = read64_0(at_14 + u32(12), params_0.scale_j_0);
    var jxy_0 : f32 = read64_0(at_14 + u32(14), params_0.scale_j_0);
    var jxz_0 : f32 = read64_0(at_14 + u32(16), params_0.scale_j_0);
    var jyz_0 : f32 = read64_0(at_14 + u32(18), params_0.scale_j_0);
    var dd_1 : f32 = dot(d_22, d_22);
    var _S414 : f32 = d_22.x;
    var _S415 : f32 = mass_1 * _S414;
    var _S416 : f32 = d_22.y;
    var _S417 : f32 = jxy_0 + _S415 * _S416;
    var _S418 : f32 = d_22.z;
    var _S419 : f32 = jxz_0 + _S415 * _S418;
    var _S420 : f32 = jyz_0 + mass_1 * _S416 * _S418;
    var com_6 : vec3<f32> = chunks_0[u32(4) * c_17].xyz + d_22;
    var principal_0 : Quat_0;
    var moments_1 : vec3<f32>;
    principal_axes_0(vec3<f32>(jxx_0 - mass_1 * (dd_1 - _S414 * _S414), _S417, _S419), vec3<f32>(_S417, jyy_0 - mass_1 * (dd_1 - _S416 * _S416), _S420), vec3<f32>(_S419, _S420, jzz_0 - mass_1 * (dd_1 - _S418 * _S418)), &(principal_0), &(moments_1));
    var _S421 : u32 = atomicLoad(&(atom_0[a_anchor_0() + c_17]));
    var anchored_0 : bool = _S421 != u32(0);
    var q_23 : Quat_0;
    var origin_10 : vec3<f32>;
    structure_pose_5(parent_0, pb_2, &(q_23), &(origin_10));
    var p_parent_0 : vec3<f32> = bodies_0[pb_2].xyz;
    var v_parent_0 : vec3<f32> = bodies_0[pb_2 + u32(3)].xyz;
    var w_parent_0 : vec3<f32> = bodies_0[pb_2 + u32(4)].xyz;
    var pos_0 : vec3<f32> = to_rubble_0(origin_10 + rotate_0(q_23, com_6));
    var orientation_0 : Quat_0 = rot_to_rubble_0(normalized_0(quat_mul_0(q_23, principal_0)));
    var _S422 : bool;
    if(anchored_0)
    {
        _S422 = true;
    }
    else
    {
        _S422 = !(mass_1 > 0.0f);
    }
    var inv_mass_3 : f32;
    if(_S422)
    {
        inv_mass_3 = 0.0f;
    }
    else
    {
        inv_mass_3 = 1.0f / mass_1;
    }
    var _S423 : vec3<f32> = vec3<f32>(0.0f);
    var inv_inertia_0 : vec3<f32>;
    if(!anchored_0)
    {
        var _S424 : f32;
        if((moments_1.x) > 0.0f)
        {
            _S424 = 1.0f / moments_1.x;
        }
        else
        {
            _S424 = 0.0f;
        }
        var _S425 : f32;
        if((moments_1.y) > 0.0f)
        {
            _S425 = 1.0f / moments_1.y;
        }
        else
        {
            _S425 = 0.0f;
        }
        var _S426 : f32;
        if((moments_1.z) > 0.0f)
        {
            _S426 = 1.0f / moments_1.z;
        }
        else
        {
            _S426 = 0.0f;
        }
        inv_inertia_0 = vec3<f32>(_S424, _S425, _S426);
    }
    else
    {
        inv_inertia_0 = _S423;
    }
    var velocity_0 : vec3<f32>;
    if(anchored_0)
    {
        velocity_0 = _S423;
    }
    else
    {
        velocity_0 = v_parent_0 + cross(w_parent_0, pos_0 - p_parent_0);
    }
    var spin_0 : vec3<f32>;
    if(anchored_0)
    {
        spin_0 = _S423;
    }
    else
    {
        spin_0 = w_parent_0;
    }
    var flags_0 : u32;
    if(anchored_0)
    {
        flags_0 = u32(0);
    }
    else
    {
        flags_0 = u32(9);
    }
    var st_2 : u32 = stage_0(c_17);
    frames_0[st_2] = vec4<f32>(pos_0, inv_mass_3);
    frames_0[st_2 + u32(1)] = quat_vec_0(orientation_0);
    frames_0[st_2 + u32(2)] = vec4<f32>(inv_inertia_0, (bitcast<f32>((flags_0))));
    frames_0[st_2 + u32(3)] = vec4<f32>(velocity_0, 0.0f);
    frames_0[st_2 + u32(4)] = vec4<f32>(spin_0, (bitcast<f32>((frame_step_0()))));
    frames_0[st_2 + u32(5)] = vec4<f32>(0.0f);
    frames_0[st_2 + u32(6)] = vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f);
    frames_0[st_2 + u32(7)] = vec4<f32>(com_6, frames_0[u32(2) * parent_0].w);
    frames_0[st_2 + u32(8)] = quat_vec_0(principal_0);
    return;
}

fn f_events_0() -> u32
{
    return u32(2) * params_0.body_count_0 + u32(9) * params_0.chunk_count_0 + u32(3) * params_0.body_count_0;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_commit(@builtin(global_invocation_id) id_24 : vec3<u32>)
{
    var c_18 : u32 = id_24.x;
    var _S427 : bool = is_root_0(c_18);
    if(!_S427)
    {
        return;
    }
    var slot_12 : u32 = work_0[w_slot_0() + c_18];
    var st_3 : u32 = stage_0(c_18);
    var region_5 : u32 = u32(0);
    loop
    {
        if(region_5 < u32(2))
        {
        }
        else
        {
            break;
        }
        var w_4 : u32 = u32(0);
        loop
        {
            if(w_4 < u32(7))
            {
            }
            else
            {
                break;
            }
            bodies_0[u32(7) * (slot_12 + region_5 * params_0.max_bodies_0) + w_4] = frames_0[st_3 + w_4];
            w_4 = w_4 + u32(1);
        }
        region_5 = region_5 + u32(1);
    }
    var _S428 : u32 = u32(2) * slot_12;
    var _S429 : u32 = st_3 + u32(7);
    frames_0[_S428] = frames_0[_S429];
    var _S430 : u32 = st_3 + u32(8);
    frames_0[_S428 + u32(1)] = frames_0[_S430];
    if((params_0.ev_frames_cap_0) != u32(0))
    {
        var _S431 : u32 = a_counters_0();
        var i_12 : u32 = atomicAdd(&(atom_0[_S431 + u32(22)]), u32(1));
        if(i_12 < (params_0.ev_frames_cap_0))
        {
            var at_15 : u32 = f_events_0() + u32(3) * i_12;
            frames_0[at_15] = vec4<f32>((bitcast<f32>((slot_12))), 0.0f, 0.0f, 0.0f);
            frames_0[at_15 + u32(1)] = frames_0[_S429];
            frames_0[at_15 + u32(2)] = frames_0[_S430];
        }
        else
        {
            var _S432 : u32 = atomicOr(&(atom_0[_S431 + u32(3)]), u32(128));
        }
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_reparent(@builtin(global_invocation_id) id_25 : vec3<u32>)
{
    var c_19 : u32 = id_25.x;
    var _S433 : bool;
    if(!live_0(c_19))
    {
        _S433 = true;
    }
    else
    {
        var _S434 : bool = dirty_0(body_of_0(c_19));
        _S433 = !_S434;
    }
    if(_S433)
    {
        return;
    }
    var r_23 : u32 = work_0[w_label_0() + c_19];
    var slot_13 : u32 = work_0[w_slot_0() + work_0[w_label_0() + c_19]];
    if(work_0[w_slot_0() + work_0[w_label_0() + c_19]] != (body_of_0(c_19)))
    {
        _S433 = (params_0.ev_moved_cap_0) != u32(0);
    }
    else
    {
        _S433 = false;
    }
    if(_S433)
    {
        var _S435 : u32 = a_counters_0();
        var i_13 : u32 = atomicAdd(&(atom_0[_S435 + u32(21)]), u32(1));
        if(i_13 < (params_0.ev_moved_cap_0))
        {
            var _S436 : u32 = a_moved_0() + u32(2) * i_13;
            atomicStore(&(atom_0[_S436]), c_19);
            atomicStore(&(atom_0[_S436 + u32(1)]), slot_13);
        }
        else
        {
            var _S437 : u32 = atomicOr(&(atom_0[_S435 + u32(3)]), u32(128));
        }
    }
    work_0[w_body_0() + c_19] = slot_13;
    var _S438 : u32 = u32(2) * slot_13;
    var _S439 : vec3<f32> = frames_0[_S438].xyz;
    var _S440 : Quat_0 = conj_0(quat_of_0(frames_0[_S438 + u32(1)]));
    var inv_mass_4 : f32 = bodies_0[u32(7) * slot_13].w;
    var _S441 : f32;
    if(inv_mass_4 > 0.0f)
    {
        _S441 = 1.0f / inv_mass_4;
    }
    else
    {
        _S441 = float_bits_0(u32(2139095040));
    }
    var c2_2 : vec4<f32> = chunks_0[u32(4) * c_19 + u32(2)];
    var first_1 : u32 = (bitcast<u32>((c2_2.z)));
    var _S442 : u32 = (bitcast<u32>((c2_2.w)));
    var _S443 : vec4<f32> = chunks_0[u32(4) * r_23 + u32(3)];
    var p_15 : u32 = first_1;
    loop
    {
        if(p_15 < (first_1 + _S442))
        {
        }
        else
        {
            break;
        }
        var _S444 : u32 = u32(2) * p_15;
        var o_4 : vec4<f32> = parts_0[_S444];
        var col_0 : u32 = (bitcast<u32>((o_4.w)));
        var rot_1 : Quat_0 = quat_of_0(parts_0[_S444 + u32(1)]);
        var _S445 : u32 = u32(4) * col_0;
        colliders_0[_S445] = vec4<f32>((bitcast<f32>((slot_13))), colliders_0[_S445].y, colliders_0[_S445].z, colliders_0[_S445].w);
        var _S446 : u32 = _S445 + u32(1);
        colliders_0[_S446] = vec4<f32>(rotate_0(_S440, o_4.xyz - _S439), colliders_0[_S446].w);
        colliders_0[_S445 + u32(2)] = quat_vec_0(normalized_0(quat_mul_0(_S440, rot_1)));
        var _S447 : u32 = u32(2) * col_0;
        collider_info_0[_S447] = vec4<u32>(collider_info_0[_S447].x, slot_13, collider_info_0[_S447].z, collider_info_0[_S447].w);
        collider_info_0[_S447 + u32(1)] = vec4<u32>((bitcast<u32>((_S441))), (bitcast<u32>((_S443.x))), (bitcast<u32>((_S443.w))), u32(0));
        p_15 = p_15 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_body_clear(@builtin(global_invocation_id) id_26 : vec3<u32>)
{
    var s_12 : u32 = id_26.x;
    if(s_12 >= (params_0.body_count_0))
    {
        return;
    }
    atomicStore(&(atom_0[a_dirty_0() + s_12]), u32(0));
    return;
}

fn slot_color_0( slot_14 : u32) -> vec3<f32>
{
    var h_5 : f32 = fract(f32(slot_14) * 0.6180340051651001f) * 6.0f;
    var f_8 : f32 = fract(h_5);
    var q_24 : f32 = 0.92000001668930054f * (1.0f - 0.62000000476837158f * f_8);
    var t_11 : f32 = 0.92000001668930054f * (1.0f - 0.62000000476837158f * (1.0f - f_8));
    var k_27 : u32 = u32(h_5);
    var _S448 : vec3<f32>;
    if(k_27 == u32(0))
    {
        _S448 = vec3<f32>(0.92000001668930054f, t_11, 0.34959998726844788f);
    }
    else
    {
        if(k_27 == u32(1))
        {
            _S448 = vec3<f32>(q_24, 0.92000001668930054f, 0.34959998726844788f);
        }
        else
        {
            if(k_27 == u32(2))
            {
                _S448 = vec3<f32>(0.34959998726844788f, 0.92000001668930054f, t_11);
            }
            else
            {
                if(k_27 == u32(3))
                {
                    _S448 = vec3<f32>(0.34959998726844788f, q_24, 0.92000001668930054f);
                }
                else
                {
                    if(k_27 == u32(4))
                    {
                        _S448 = vec3<f32>(t_11, 0.34959998726844788f, 0.92000001668930054f);
                    }
                    else
                    {
                        _S448 = vec3<f32>(0.92000001668930054f, 0.34959998726844788f, q_24);
                    }
                }
            }
        }
    }
    return _S448;
}

fn write_object_0( o_5 : u32,  q_25 : Quat_0,  t_12 : vec3<f32>,  color_0 : vec4<f32>)
{
    var x_7 : vec3<f32> = rotate_0(q_25, vec3<f32>(1.0f, 0.0f, 0.0f));
    var y_2 : vec3<f32> = rotate_0(q_25, vec3<f32>(0.0f, 1.0f, 0.0f));
    var z_3 : vec3<f32> = rotate_0(q_25, vec3<f32>(0.0f, 0.0f, 1.0f));
    var _S449 : u32 = u32(4) * o_5;
    objects_0[_S449] = vec4<f32>(x_7.x, y_2.x, z_3.x, t_12.x);
    objects_0[_S449 + u32(1)] = vec4<f32>(x_7.y, y_2.y, z_3.y, t_12.y);
    objects_0[_S449 + u32(2)] = vec4<f32>(x_7.z, y_2.z, z_3.z, t_12.z);
    objects_0[_S449 + u32(3)] = color_0;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_view_chunks(@builtin(global_invocation_id) id_27 : vec3<u32>)
{
    var k_28 : u32 = id_27.x;
    if(!live_0(k_28))
    {
        return;
    }
    var _S450 : u32 = u32(3) * k_28;
    var v0_0 : vec4<f32> = view_chunks_0[_S450];
    var _S451 : u32 = (bitcast<u32>((v0_0.w)));
    if(_S451 == u32(4294967295))
    {
        return;
    }
    var slot_15 : u32 = body_of_0(k_28);
    var b_52 : u32 = u32(7) * slot_15;
    var q_26 : Quat_0;
    var origin_11 : vec3<f32>;
    structure_pose_5(slot_15, b_52, &(q_26), &(origin_11));
    var _S452 : u32 = _S450 + u32(2);
    var base_2 : vec3<f32> = view_chunks_0[_S452].xyz;
    var fixed_0 : bool = (bodies_0[b_52].w) == 0.0f;
    var _S453 : bool;
    if((view_0.mode_0) == u32(0))
    {
        _S453 = true;
    }
    else
    {
        _S453 = (view_0.mode_0) == u32(3);
    }
    var surface_0 : f32;
    if(_S453)
    {
        surface_0 = max(view_chunks_0[_S452].w, 1.0f);
    }
    else
    {
        surface_0 = 1.0f;
    }
    var color_1 : vec3<f32>;
    if((view_0.mode_0) == u32(1))
    {
        var _S454 : f32 = max(length(bodies_0[b_52 + u32(3)].xyz), length(bodies_0[b_52 + u32(4)].xyz));
        if(fixed_0)
        {
            color_1 = vec3<f32>(0.44999998807907104f, 0.44999998807907104f, 0.47999998927116394f);
        }
        else
        {
            if(_S454 > (view_0.rest_speed_0))
            {
                color_1 = vec3<f32>(1.0f, 0.44999998807907104f, 0.11999999731779099f);
            }
            else
            {
                color_1 = vec3<f32>(0.25f, 0.44999998807907104f, 0.85000002384185791f);
            }
        }
    }
    else
    {
        if((view_0.mode_0) == u32(2))
        {
            color_1 = slot_color_0(slot_15);
        }
        else
        {
            if((view_0.mode_0) == u32(3))
            {
                color_1 = base_2;
            }
            else
            {
                if(fixed_0)
                {
                    color_1 = base_2;
                }
                else
                {
                    color_1 = vec3<f32>(0.44999998807907104f) * base_2 + vec3<f32>(0.55000001192092896f) * slot_color_0(slot_15);
                }
            }
        }
    }
    write_object_0(_S451, normalized_0(quat_mul_0(q_26, quat_of_0(view_chunks_0[_S450 + u32(1)]))), origin_11 + rotate_0(q_26, v0_0.xyz), vec4<f32>(color_1, surface_0));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_view_shots(@builtin(global_invocation_id) id_28 : vec3<u32>)
{
    var i_14 : u32 = id_28.x;
    if(i_14 >= (view_0.shot_count_1))
    {
        return;
    }
    var b_53 : u32 = u32(7) * shot_bodies_0[i_14];
    var o_6 : u32 = view_0.impactor_base_0 + i_14;
    if((bodies_0[b_53].w) == 0.0f)
    {
        var w_5 : u32 = u32(0);
        loop
        {
            if(w_5 < u32(4))
            {
            }
            else
            {
                break;
            }
            objects_0[u32(4) * o_6 + w_5] = vec4<f32>(0.0f);
            w_5 = w_5 + u32(1);
        }
        return;
    }
    write_object_0(o_6, rot_from_rubble_0(quat_of_0(bodies_0[b_53 + u32(1)])), from_rubble_0(bodies_0[b_53].xyz), vec4<f32>(0.30000001192092896f, 0.31000000238418579f, 0.34000000357627869f, 4.0f));
    return;
}

fn chunk_world_0( k_29 : u32) -> vec3<f32>
{
    var slot_16 : u32 = body_of_0(k_29);
    var q_27 : Quat_0;
    var origin_12 : vec3<f32>;
    structure_pose_3(slot_16, u32(7) * slot_16, &(q_27), &(origin_12));
    return origin_12 + rotate_0(q_27, view_chunks_0[u32(3) * k_29].xyz);
}

fn write_line_vertex_0( v_14 : u32,  p_16 : vec3<f32>)
{
    var _S455 : u32 = u32(7) * v_14;
    lines_0[_S455] = p_16.x;
    lines_0[_S455 + u32(1)] = p_16.y;
    lines_0[_S455 + u32(2)] = p_16.z;
    lines_0[_S455 + u32(3)] = 1.0f;
    lines_0[_S455 + u32(4)] = 0.86000001430511475f;
    lines_0[_S455 + u32(5)] = 0.25f;
    lines_0[_S455 + u32(6)] = 1.0f;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_view_bonds(@builtin(global_invocation_id) id_29 : vec3<u32>)
{
    var i_15 : u32 = id_29.x;
    if(i_15 >= (params_0.bond_used_0))
    {
        return;
    }
    var bond_6 : vec4<u32> = bonds_0[i_15];
    var a_10 : vec3<f32> = chunk_world_0(bond_6.x);
    var b_54 : vec3<f32>;
    if(work_0[w_alive_0() + i_15] != u32(0))
    {
        b_54 = chunk_world_0(bond_6.y);
    }
    else
    {
        b_54 = a_10;
    }
    var _S456 : u32 = u32(2) * i_15;
    write_line_vertex_0(_S456, a_10);
    write_line_vertex_0(_S456 + u32(1), b_54);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_reset(@builtin(global_invocation_id) id_30 : vec3<u32>)
{
    var b_55 : u32 = id_30.x;
    if(b_55 >= (params_0.body_count_0))
    {
        return;
    }
    var at_16 : u32 = a_strike_0() + u32(9) * b_55;
    var w_6 : u32 = u32(0);
    loop
    {
        if(w_6 < u32(3))
        {
        }
        else
        {
            break;
        }
        atomicStore(&(atom_0[at_16 + w_6]), u32(4294967295));
        atomicStore(&(atom_0[at_16 + u32(3) + w_6]), u32(0));
        w_6 = w_6 + u32(1);
    }
    atomicStore(&(atom_0[at_16 + u32(6)]), u32(2139095040));
    atomicStore(&(atom_0[at_16 + u32(7)]), u32(2139095040));
    atomicStore(&(atom_0[at_16 + u32(8)]), u32(4294967295));
    frames_0[strike_at_0(b_55)][i32(3)] = 0.0f;
    return;
}

fn chunk_box_world_2( k_30 : u32,  q_28 : ptr<function, Quat_0>) -> vec3<f32>
{
    var slot_17 : u32 = body_of_0(k_30);
    var origin_13 : vec3<f32>;
    structure_pose_0(slot_17, u32(7) * slot_17, &((*q_28)), &(origin_13));
    return origin_13 + rotate_0((*q_28), geometry_0[u32(3) * k_30].xyz);
}

fn chunk_box_world_3( k_31 : u32,  q_29 : ptr<function, Quat_0>) -> vec3<f32>
{
    var slot_18 : u32 = body_of_0(k_31);
    var origin_14 : vec3<f32>;
    structure_pose_5(slot_18, u32(7) * slot_18, &((*q_29)), &(origin_14));
    return origin_14 + rotate_0((*q_29), geometry_0[u32(3) * k_31].xyz);
}

fn ordered_0( f_9 : f32) -> u32
{
    var u_7 : u32 = (bitcast<u32>((f_9)));
    var _S457 : u32;
    if(((u_7 & (u32(2147483648)))) != u32(0))
    {
        _S457 = ~u_7;
    }
    else
    {
        _S457 = (u_7 | (u32(2147483648)));
    }
    return _S457;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_bounds(@builtin(global_invocation_id) id_31 : vec3<u32>)
{
    var k_32 : u32 = id_31.x;
    var _S458 : bool;
    if(!live_0(k_32))
    {
        _S458 = true;
    }
    else
    {
        _S458 = (params_0.shot_count_0) == u32(0);
    }
    if(_S458)
    {
        return;
    }
    var q_30 : Quat_0;
    var _S459 : vec3<f32> = chunk_box_world_3(k_32, &(q_30));
    var _S460 : f32 = geometry_0[u32(3) * k_32].w;
    var _S461 : u32 = a_strike_0() + u32(9) * body_of_0(k_32);
    var ax_1 : u32 = u32(0);
    loop
    {
        if(ax_1 < u32(3))
        {
        }
        else
        {
            break;
        }
        var _S462 : u32 = ax_1;
        var _S463 : u32 = atomicMin(&(atom_0[_S461 + ax_1]), ordered_0(_S459[ax_1] - _S460));
        var _S464 : u32 = atomicMax(&(atom_0[_S461 + u32(3) + ax_1]), ordered_0(_S459[_S462] + _S460));
        ax_1 = ax_1 + u32(1);
    }
    return;
}

fn unordered_0( u_8 : u32) -> f32
{
    var _S465 : u32;
    if(((u_8 & (u32(2147483648)))) != u32(0))
    {
        _S465 = (u_8 & (u32(2147483647)));
    }
    else
    {
        _S465 = ~u_8;
    }
    return (bitcast<f32>((_S465)));
}

fn shot_motion_0( k_33 : u32,  c_20 : ptr<function, vec3<f32>>,  vs_0 : ptr<function, vec3<f32>>,  q_31 : ptr<function, Quat_0>)
{
    var _S466 : u32 = u32(5) * k_33;
    var slot_19 : u32 = (bitcast<u32>((shots_0[_S466].x)));
    var sb_1 : u32 = u32(7) * slot_19;
    (*c_20) = from_rubble_0(bodies_0[sb_1].xyz);
    (*vs_0) = from_rubble_0(bodies_0[sb_1 + u32(3)].xyz);
    var _S467 : u32 = sb_1 + u32(1);
    (*q_31) = rot_from_rubble_0(quat_of_0(bodies_0[_S467]));
    var fixed_at_0 : vec4<f32> = shots_0[_S466 + u32(2)];
    var _S468 : f32 = fixed_at_0.w;
    if(_S468 == 0.0f)
    {
        return;
    }
    var p_17 : vec3<f32>;
    if(_S468 == 1.0f)
    {
        var qs_0 : Quat_0;
        var os_0 : vec3<f32>;
        structure_pose_0(slot_19, sb_1, &(qs_0), &(os_0));
        p_17 = os_0 + rotate_0(qs_0, fixed_at_0.xyz);
    }
    else
    {
        var qb_0 : Quat_0 = quat_of_0(bodies_0[_S467]);
        var _S469 : vec3<f32> = from_rubble_0(bodies_0[sb_1].xyz + rotate_0(qb_0, fixed_at_0.xyz));
        (*q_31) = normalized_0(rot_from_rubble_0(quat_mul_0(qb_0, quat_of_0(shots_0[_S466 + u32(3)]))));
        p_17 = _S469;
    }
    (*vs_0) = (*vs_0) + cross(from_rubble_0(bodies_0[sb_1 + u32(4)].xyz), p_17 - (*c_20));
    (*c_20) = p_17;
    return;
}

fn shot_motion_1( k_34 : u32,  c_21 : ptr<function, vec3<f32>>,  vs_1 : ptr<function, vec3<f32>>,  q_32 : ptr<function, Quat_0>)
{
    var _S470 : u32 = u32(5) * k_34;
    var slot_20 : u32 = (bitcast<u32>((shots_0[_S470].x)));
    var sb_2 : u32 = u32(7) * slot_20;
    (*c_21) = from_rubble_0(bodies_0[sb_2].xyz);
    (*vs_1) = from_rubble_0(bodies_0[sb_2 + u32(3)].xyz);
    var _S471 : u32 = sb_2 + u32(1);
    (*q_32) = rot_from_rubble_0(quat_of_0(bodies_0[_S471]));
    var fixed_at_1 : vec4<f32> = shots_0[_S470 + u32(2)];
    var _S472 : f32 = fixed_at_1.w;
    if(_S472 == 0.0f)
    {
        return;
    }
    var p_18 : vec3<f32>;
    if(_S472 == 1.0f)
    {
        var qs_1 : Quat_0;
        var os_1 : vec3<f32>;
        structure_pose_5(slot_20, sb_2, &(qs_1), &(os_1));
        p_18 = os_1 + rotate_0(qs_1, fixed_at_1.xyz);
    }
    else
    {
        var qb_1 : Quat_0 = quat_of_0(bodies_0[_S471]);
        var _S473 : vec3<f32> = from_rubble_0(bodies_0[sb_2].xyz + rotate_0(qb_1, fixed_at_1.xyz));
        (*q_32) = normalized_0(rot_from_rubble_0(quat_mul_0(qb_1, quat_of_0(shots_0[_S470 + u32(3)]))));
        p_18 = _S473;
    }
    (*vs_1) = (*vs_1) + cross(from_rubble_0(bodies_0[sb_2 + u32(4)].xyz), p_18 - (*c_21));
    (*c_21) = p_18;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_find(@builtin(global_invocation_id) id_32 : vec3<u32>)
{
    var b_56 : u32 = id_32.x;
    var _S474 : bool;
    if(b_56 >= (params_0.body_count_0))
    {
        _S474 = true;
    }
    else
    {
        _S474 = (params_0.shot_count_0) == u32(0);
    }
    if(_S474)
    {
        return;
    }
    var at_17 : u32 = a_strike_0() + u32(9) * b_56;
    var _S475 : u32 = atomicLoad(&(atom_0[at_17]));
    if(_S475 == u32(4294967295))
    {
        return;
    }
    var _S476 : u32 = atomicLoad(&(atom_0[at_17]));
    var _S477 : f32 = unordered_0(_S476);
    var _S478 : u32 = atomicLoad(&(atom_0[at_17 + u32(1)]));
    var _S479 : f32 = unordered_0(_S478);
    var _S480 : u32 = atomicLoad(&(atom_0[at_17 + u32(2)]));
    var _S481 : vec3<f32> = vec3<f32>(_S477, _S479, unordered_0(_S480));
    var _S482 : u32 = atomicLoad(&(atom_0[at_17 + u32(3)]));
    var _S483 : f32 = unordered_0(_S482);
    var _S484 : u32 = atomicLoad(&(atom_0[at_17 + u32(4)]));
    var _S485 : f32 = unordered_0(_S484);
    var _S486 : u32 = atomicLoad(&(atom_0[at_17 + u32(5)]));
    var _S487 : vec3<f32> = vec3<f32>(_S483, _S485, unordered_0(_S486));
    var _S488 : vec3<f32> = from_rubble_0(bodies_0[u32(7) * b_56 + u32(3)].xyz);
    var _S489 : f32 = float_bits_0(u32(2139095040));
    var k_35 : u32 = u32(0);
    loop
    {
        if(k_35 < (params_0.shot_count_0))
        {
        }
        else
        {
            break;
        }
        var info_2 : vec4<f32> = shots_0[u32(5) * k_35];
        var slot_21 : u32 = (bitcast<u32>((info_2.x)));
        if((bodies_0[u32(7) * slot_21].w) == 0.0f)
        {
            _S474 = true;
        }
        else
        {
            _S474 = slot_21 == b_56;
        }
        if(_S474)
        {
            k_35 = k_35 + u32(1);
            continue;
        }
        var c_22 : vec3<f32>;
        var vs_2 : vec3<f32>;
        var qs_2 : Quat_0;
        shot_motion_1(k_35, &(c_22), &(vs_2), &(qs_2));
        var rel_3 : vec3<f32> = vs_2 - _S488;
        if(!((length(rel_3)) > (params_0.strike_speed_0)))
        {
            k_35 = k_35 + u32(1);
            continue;
        }
        var _S490 : vec3<f32> = vec3<f32>(info_2.y);
        var _S491 : vec3<f32> = _S481 - _S490;
        var _S492 : vec3<f32> = _S487 + _S490;
        var t0_1 : f32 = 0.0f;
        var t1_1 : f32 = params_0.dt_0;
        var ax_2 : u32 = u32(0);
        loop
        {
            if(ax_2 < u32(3))
            {
            }
            else
            {
                break;
            }
            var _S493 : u32 = ax_2;
            if((abs(rel_3[ax_2])) < 9.999999960041972e-13f)
            {
                var _S494 : bool;
                if((c_22[ax_2]) < (_S491[ax_2]))
                {
                    _S494 = true;
                }
                else
                {
                    _S494 = (c_22[ax_2]) > (_S492[ax_2]);
                }
                var t0_2 : f32;
                if(_S494)
                {
                    t0_2 = _S489;
                }
                else
                {
                    t0_2 = t0_1;
                }
                t0_1 = t0_2;
                ax_2 = ax_2 + u32(1);
                continue;
            }
            var ta_1 : f32 = (_S491[ax_2] - c_22[ax_2]) / rel_3[_S493];
            var tb_1 : f32 = (_S492[ax_2] - c_22[ax_2]) / rel_3[_S493];
            var _S495 : f32 = min(t1_1, max(ta_1, tb_1));
            t0_1 = max(t0_1, min(ta_1, tb_1));
            t1_1 = _S495;
            ax_2 = ax_2 + u32(1);
        }
        if(t0_1 <= t1_1)
        {
            var st_4 : u32 = strike_at_0(b_56);
            frames_0[st_4] = vec4<f32>(c_22, f32(k_35 + u32(1)));
            frames_0[st_4 + u32(1)] = vec4<f32>(rel_3, t0_1);
            var _S496 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(23)]), u32(1));
            return;
        }
        k_35 = k_35 + u32(1);
    }
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_strike_gate(@builtin(global_invocation_id) id_33 : vec3<u32>)
{
    var _S497 : u32 = a_counters_0() + u32(23);
    var _S498 : u32 = atomicLoad(&(atom_0[_S497]));
    var hit_0 : bool = _S498 != u32(0);
    atomicStore(&(atom_0[_S497]), u32(0));
    var il_x_0 : u32;
    if(hit_0)
    {
        var _S499 : u32 = groups_of_0(params_0.chunk_used_0, u32(64));
        il_x_0 = _S499;
    }
    else
    {
        il_x_0 = u32(0);
    }
    set_args_0(u32(25), il_x_0);
    if(hit_0)
    {
        var _S500 : u32 = groups_of_0(params_0.bond_used_0, u32(64));
        il_x_0 = _S500;
    }
    else
    {
        il_x_0 = u32(0);
    }
    set_args_0(u32(26), il_x_0);
    if(hit_0)
    {
        var _S501 : u32 = groups_of_0(params_0.body_count_0, u32(64));
        il_x_0 = _S501;
    }
    else
    {
        il_x_0 = u32(0);
    }
    set_args_0(u32(27), il_x_0);
    if(hit_0)
    {
        var _S502 : u32 = groups_of_0(params_0.shot_count_0, u32(64));
        il_x_0 = _S502;
    }
    else
    {
        il_x_0 = u32(0);
    }
    set_args_0(u32(28), il_x_0);
    var _S503 : i32;
    if(hit_0)
    {
        _S503 = i32(1);
    }
    else
    {
        _S503 = i32(0);
    }
    set_args_0(u32(29), u32(_S503));
    var b_57 : u32 = params_0.body_count_0;
    var _S504 : bool;
    if(hit_0)
    {
        _S504 = b_57 > u32(0);
    }
    else
    {
        _S504 = false;
    }
    if(_S504)
    {
        il_x_0 = min(b_57, u32(65535));
    }
    else
    {
        il_x_0 = u32(0);
    }
    if(hit_0)
    {
        _S504 = b_57 > u32(0);
    }
    else
    {
        _S504 = false;
    }
    var il_y_0 : u32;
    if(_S504)
    {
        il_y_0 = (b_57 + u32(65535) - u32(1)) / u32(65535);
    }
    else
    {
        il_y_0 = u32(1);
    }
    args_0[u32(90)] = il_x_0;
    args_0[u32(91)] = il_y_0;
    args_0[u32(92)] = u32(1);
    var _S505 : u32 = min(params_0.shot_count_0, u32(1024));
    if(hit_0)
    {
        il_x_0 = _S505;
    }
    else
    {
        il_x_0 = u32(0);
    }
    set_args_0(u32(31), il_x_0);
    return;
}

fn struck_2( b_58 : u32,  shot_5 : ptr<function, u32>) -> bool
{
    var k_36 : u32 = u32(frames_0[strike_at_0(b_58)].w);
    (*shot_5) = k_36 - u32(1);
    return k_36 != u32(0);
}

fn shot_is_box_0( k_37 : u32) -> bool
{
    return (shots_0[u32(5) * k_37 + u32(2)].w) == 2.0f;
}

fn box_extent_0( q_33 : Quat_0,  half_2 : vec3<f32>,  axis_1 : vec3<f32>) -> f32
{
    return half_2.x * abs(dot(rotate_0(q_33, vec3<f32>(1.0f, 0.0f, 0.0f)), axis_1)) + half_2.y * abs(dot(rotate_0(q_33, vec3<f32>(0.0f, 1.0f, 0.0f)), axis_1)) + half_2.z * abs(dot(rotate_0(q_33, vec3<f32>(0.0f, 0.0f, 1.0f)), axis_1));
}

fn sweep_axis_0( axis_2 : vec3<f32>,  o_7 : vec3<f32>,  rel_4 : vec3<f32>,  ext_2 : f32,  t_in_7 : ptr<function, f32>,  t_out_0 : ptr<function, f32>)
{
    var inf_1 : f32 = float_bits_0(u32(2139095040));
    var p_19 : f32 = dot(o_7, axis_2);
    var dv_1 : f32 = dot(rel_4, axis_2);
    if((abs(dv_1)) < 9.999999960041972e-13f)
    {
        if((abs(p_19)) > ext_2)
        {
            (*t_in_7) = inf_1;
        }
        return;
    }
    var ta_2 : f32 = (- ext_2 - p_19) / dv_1;
    var tb_2 : f32 = (ext_2 - p_19) / dv_1;
    (*t_in_7) = max((*t_in_7), min(ta_2, tb_2));
    (*t_out_0) = min((*t_out_0), max(ta_2, tb_2));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_entry(@builtin(global_invocation_id) id_34 : vec3<u32>)
{
    var k_38 : u32 = id_34.x;
    var _S506 : bool;
    if(!live_0(k_38))
    {
        _S506 = true;
    }
    else
    {
        _S506 = (params_0.shot_count_0) == u32(0);
    }
    if(_S506)
    {
        return;
    }
    var b_59 : u32 = body_of_0(k_38);
    var shot_6 : u32;
    var _S507 : bool = struck_2(b_59, &(shot_6));
    if(!_S507)
    {
        return;
    }
    var _S508 : u32 = strike_at_0(b_59);
    var s1_4 : vec4<f32> = frames_0[_S508 + u32(1)];
    var from_1 : vec3<f32> = frames_0[_S508].xyz;
    var rel_5 : vec3<f32> = frames_0[_S508 + u32(1)].xyz;
    var d_23 : vec3<f32> = rel_5 / vec3<f32>(max(length(rel_5), 9.999999960041972e-13f));
    var _S509 : f32 = shots_0[u32(5) * shot_6].y;
    var q_34 : Quat_0;
    var cc_1 : vec3<f32> = chunk_box_world_3(k_38, &(q_34));
    var _S510 : u32 = u32(3) * k_38;
    var _S511 : Quat_0 = normalized_0(quat_mul_0(q_34, quat_of_0(geometry_0[_S510 + u32(2)])));
    var _S512 : vec3<f32> = geometry_0[_S510 + u32(1)].xyz;
    var _S513 : f32 = float_bits_0(u32(2139095040));
    var t_in_8 : f32 = 0.0f;
    var t_out_1 : f32 = params_0.dt_0;
    var i_16 : u32;
    if(shot_is_box_0(shot_6))
    {
        var c_23 : vec3<f32>;
        var vs_3 : vec3<f32>;
        var qs_3 : Quat_0;
        shot_motion_1(shot_6, &(c_23), &(vs_3), &(qs_3));
        var _S514 : vec3<f32> = shots_0[u32(5) * shot_6 + u32(4)].xyz;
        var _S515 : vec3<f32> = from_1 - cc_1;
        i_16 = u32(0);
        loop
        {
            if(i_16 < u32(3))
            {
            }
            else
            {
                break;
            }
            var _S516 : vec3<f32> = vec3<f32>(0.0f);
            var e_3 : vec3<f32> = _S516;
            e_3[i_16] = 1.0f;
            var a_11 : vec3<f32> = rotate_0(_S511, e_3);
            var b_60 : vec3<f32> = rotate_0(qs_3, e_3);
            sweep_axis_0(a_11, _S515, rel_5, _S512[i_16] + box_extent_0(qs_3, _S514, a_11), &(t_in_8), &(t_out_1));
            sweep_axis_0(b_60, _S515, rel_5, box_extent_0(_S511, _S512, b_60) + _S514[i_16], &(t_in_8), &(t_out_1));
            var j_7 : u32 = u32(0);
            loop
            {
                if(j_7 < u32(3))
                {
                }
                else
                {
                    break;
                }
                var f_10 : vec3<f32> = _S516;
                f_10[j_7] = 1.0f;
                var n_4 : vec3<f32> = cross(a_11, rotate_0(qs_3, f_10));
                var len_0 : f32 = length(n_4);
                if(len_0 < 9.99999997475242708e-07f)
                {
                    j_7 = j_7 + u32(1);
                    continue;
                }
                var n_5 : vec3<f32> = n_4 / vec3<f32>(len_0);
                sweep_axis_0(n_5, _S515, rel_5, box_extent_0(_S511, _S512, n_5) + box_extent_0(qs_3, _S514, n_5), &(t_in_8), &(t_out_1));
                j_7 = j_7 + u32(1);
            }
            i_16 = i_16 + u32(1);
        }
    }
    else
    {
        i_16 = u32(0);
        loop
        {
            if(i_16 < u32(3))
            {
            }
            else
            {
                break;
            }
            var e_4 : vec3<f32> = vec3<f32>(0.0f);
            e_4[i_16] = 1.0f;
            var axis_3 : vec3<f32> = rotate_0(_S511, e_4);
            var o_8 : f32 = dot(from_1 - cc_1, axis_3);
            var dv_2 : f32 = dot(rel_5, axis_3);
            var ext_3 : f32 = _S512[i_16] + _S509;
            if((abs(dv_2)) < 9.999999960041972e-13f)
            {
                if((abs(o_8)) > ext_3)
                {
                    t_in_8 = _S513;
                }
                i_16 = i_16 + u32(1);
                continue;
            }
            var ta_3 : f32 = (- ext_3 - o_8) / dv_2;
            var tb_3 : f32 = (ext_3 - o_8) / dv_2;
            t_in_8 = max(t_in_8, min(ta_3, tb_3));
            t_out_1 = min(t_out_1, max(ta_3, tb_3));
            i_16 = i_16 + u32(1);
        }
    }
    var at_18 : u32 = a_strike_0() + u32(9) * b_59;
    if(t_in_8 <= t_out_1)
    {
        var _S517 : u32 = atomicMin(&(atom_0[at_18 + u32(6)]), (bitcast<u32>((t_in_8))));
    }
    var r_24 : vec3<f32> = cc_1 - (from_1 + rel_5 * vec3<f32>(s1_4.w));
    var along_1 : f32 = dot(r_24, d_23);
    var _S518 : u32 = (bitcast<u32>((length(r_24 - d_23 * vec3<f32>(along_1)) + abs(along_1) * 0.00100000004749745f)));
    atomicStore(&(atom_0[a_strike_dist_0() + k_38]), _S518);
    var _S519 : u32 = atomicMin(&(atom_0[at_18 + u32(7)]), _S518);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_nearest(@builtin(global_invocation_id) id_35 : vec3<u32>)
{
    var k_39 : u32 = id_35.x;
    var _S520 : bool;
    if(!live_0(k_39))
    {
        _S520 = true;
    }
    else
    {
        _S520 = (params_0.shot_count_0) == u32(0);
    }
    if(_S520)
    {
        return;
    }
    var b_61 : u32 = body_of_0(k_39);
    var shot_7 : u32;
    if(!struck_2(b_61, &(shot_7)))
    {
        return;
    }
    var at_19 : u32 = a_strike_0() + u32(9) * b_61;
    var _S521 : u32 = atomicLoad(&(atom_0[a_strike_dist_0() + k_39]));
    var _S522 : u32 = atomicLoad(&(atom_0[at_19 + u32(7)]));
    if(_S521 == _S522)
    {
        var _S523 : u32 = atomicMin(&(atom_0[at_19 + u32(8)]), k_39);
    }
    return;
}

fn shot_lead_0( k_40 : u32,  d_24 : vec3<f32>) -> f32
{
    if(!shot_is_box_0(k_40))
    {
        return shots_0[u32(5) * k_40].y;
    }
    var c_24 : vec3<f32>;
    var vs_4 : vec3<f32>;
    var qs_4 : Quat_0;
    shot_motion_0(k_40, &(c_24), &(vs_4), &(qs_4));
    return box_extent_0(qs_4, shots_0[u32(5) * k_40 + u32(4)].xyz, d_24);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_force(@builtin(global_invocation_id) id_36 : vec3<u32>)
{
    var b_62 : u32 = id_36.x;
    var _S524 : bool;
    if(b_62 >= (params_0.body_count_0))
    {
        _S524 = true;
    }
    else
    {
        _S524 = (params_0.shot_count_0) == u32(0);
    }
    if(_S524)
    {
        return;
    }
    var shot_8 : u32;
    var _S525 : bool = struck_2(b_62, &(shot_8));
    if(!_S525)
    {
        return;
    }
    var at_20 : u32 = a_strike_0() + u32(9) * b_62;
    var _S526 : u32 = atomicLoad(&(atom_0[at_20 + u32(6)]));
    var t_in_9 : f32 = (bitcast<f32>((_S526)));
    var entry_9 : u32 = atomicLoad(&(atom_0[at_20 + u32(8)]));
    var st_5 : u32 = strike_at_0(b_62);
    if(!(t_in_9 <= (params_0.dt_0)))
    {
        _S524 = true;
    }
    else
    {
        _S524 = entry_9 == u32(4294967295);
    }
    if(_S524)
    {
        frames_0[st_5][i32(3)] = 0.0f;
        return;
    }
    var rel_6 : vec3<f32> = frames_0[st_5 + u32(1)].xyz;
    var speed_16 : f32 = length(rel_6);
    var d_25 : vec3<f32> = rel_6 / vec3<f32>(max(speed_16, 9.999999960041972e-13f));
    var info_3 : vec4<f32> = shots_0[u32(5) * shot_8];
    var _S527 : f32 = max(info_3.z, 0.00100000004749745f);
    var m_imp_0 : f32 = info_3.w;
    var e_imp_0 : f32 = shots_0[u32(5) * shot_8 + u32(1)].x;
    var contact_19 : vec3<f32> = frames_0[st_5].xyz + rel_6 * vec3<f32>(t_in_9) + d_25 * vec3<f32>(shot_lead_0(shot_8, d_25));
    var inv_mass_5 : f32 = bodies_0[u32(7) * b_62].w;
    var anchored_1 : bool = inv_mass_5 == 0.0f;
    var m_body_1 : f32;
    if(anchored_1)
    {
        m_body_1 = 0.0f;
    }
    else
    {
        m_body_1 = 1.0f / inv_mass_5;
    }
    var m_eff_6 : f32;
    if(anchored_1)
    {
        m_eff_6 = m_imp_0;
    }
    else
    {
        m_eff_6 = m_imp_0 * m_body_1 / (m_imp_0 + m_body_1);
    }
    var modulus_1 : f32 = 1.0f / (1.0f / e_imp_0 + 1.0f / geometry_0[u32(3) * entry_9 + u32(1)].w);
    frames_0[st_5 + u32(2)] = vec4<f32>(contact_19, m_eff_6 * speed_16 / (2.86999988555908203f * pow(m_eff_6 * m_eff_6 / (_S527 * modulus_1 * modulus_1 * max(speed_16, 0.00100000004749745f)), 0.20000000298023224f)));
    return;
}

fn strike_share_breaks_0( bond_7 : vec4<u32>,  contact_20 : vec3<f32>,  force_2 : f32) -> bool
{
    var q_35 : Quat_0;
    var pa_2 : vec3<f32> = chunk_box_world_2(bond_7.x, &(q_35));
    var pb_3 : vec3<f32> = chunk_box_world_2(bond_7.y, &(q_35));
    var dist_0 : f32 = length(vec3<f32>(0.5f) * (pa_2 + pb_3) - contact_20);
    return (force_2 * min(1.0f, (bitcast<f32>((bond_7.w))) / (6.28318548202514648f * max(dist_0 * dist_0, 9.999999960041972e-13f)))) > (bitcast<f32>((bond_7.z)));
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_breaks(@builtin(global_invocation_id) id_37 : vec3<u32>)
{
    var i_17 : u32 = id_37.x;
    var _S528 : bool;
    if(i_17 >= (params_0.bond_used_0))
    {
        _S528 = true;
    }
    else
    {
        _S528 = (params_0.shot_count_0) == u32(0);
    }
    if(_S528)
    {
        _S528 = true;
    }
    else
    {
        _S528 = work_0[w_alive_0() + i_17] == u32(0);
    }
    if(_S528)
    {
        return;
    }
    var bond_8 : vec4<u32> = bonds_0[i_17];
    var b_63 : u32 = body_of_0(bond_8.x);
    var shot_9 : u32;
    if(!struck_2(b_63, &(shot_9)))
    {
        return;
    }
    if(strike_share_breaks_0(bond_8, frames_0[strike_at_0(b_63) + u32(2)].xyz, frames_0[strike_at_0(b_63) + u32(2)].w))
    {
        work_0[w_alive_0() + i_17] = u32(0);
        var _S529 : u32 = atomicOr(&(atom_0[a_dirty_0() + b_63]), u32(1));
        var _S530 : u32 = a_counters_0();
        var _S531 : u32 = atomicAdd(&(atom_0[_S530]), u32(1));
        var _S532 : u32 = atomicAdd(&(atom_0[_S530 + u32(1)]), u32(1));
        event_broken_0(i_17);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_radial(@builtin(global_invocation_id) id_38 : vec3<u32>)
{
    var i_18 : u32 = id_38.x;
    var _S533 : bool;
    if(i_18 >= (params_0.bond_used_0))
    {
        _S533 = true;
    }
    else
    {
        _S533 = (params_0.shot_count_0) == u32(0);
    }
    if(_S533)
    {
        _S533 = true;
    }
    else
    {
        _S533 = work_0[w_alive_0() + i_18] == u32(0);
    }
    if(_S533)
    {
        return;
    }
    var bond_9 : vec4<u32> = bonds_0[i_18];
    var _S534 : u32 = bond_9.x;
    var b_64 : u32 = body_of_0(_S534);
    var shot_10 : u32;
    if(!struck_2(b_64, &(shot_10)))
    {
        return;
    }
    var contact_21 : vec3<f32> = frames_0[strike_at_0(b_64) + u32(2)].xyz;
    var q_36 : Quat_0;
    var pa_3 : vec3<f32> = chunk_box_world_3(_S534, &(q_36));
    var pb_4 : vec3<f32> = chunk_box_world_3(bond_9.y, &(q_36));
    if((length(vec3<f32>(0.5f) * (pa_3 + pb_4) - contact_21)) <= (params_0.strike_radius_0))
    {
        work_0[w_alive_0() + i_18] = u32(0);
        var _S535 : u32 = atomicOr(&(atom_0[a_dirty_0() + b_64]), u32(1));
        var _S536 : u32 = a_counters_0();
        var _S537 : u32 = atomicAdd(&(atom_0[_S536]), u32(1));
        var _S538 : u32 = atomicAdd(&(atom_0[_S536 + u32(1)]), u32(1));
        event_broken_0(i_18);
    }
    return;
}

fn a_lp_0( b_65 : u32) -> u32
{
    return a_strike_0() + u32(9) * params_0.body_count_0 + u32(14) * b_65;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_clear(@builtin(global_invocation_id) id_39 : vec3<u32>)
{
    var b_66 : u32 = id_39.x;
    if(b_66 >= (params_0.body_count_0))
    {
        return;
    }
    var at_21 : u32 = a_lp_0(b_66);
    var w_7 : u32 = u32(0);
    loop
    {
        if(w_7 < u32(12))
        {
        }
        else
        {
            break;
        }
        atomicStore(&(atom_0[at_21 + w_7]), u32(0));
        w_7 = w_7 + u32(1);
    }
    atomicStore(&(atom_0[at_21 + u32(12)]), u32(4294967295));
    atomicStore(&(atom_0[at_21 + u32(13)]), u32(0));
    return;
}

fn st_f_0( k_41 : u32,  state_0 : u32) -> u32
{
    return u32(22) * k_41 + state_0 + u32(6);
}

fn lp_f_0( k_42 : u32) -> u32
{
    return st_f_0(k_42, u32(0));
}

fn add64w_0( at_22 : u32,  value_3 : f32,  scale_2 : f32)
{
    var x_8 : f32 = round(value_3 * scale_2);
    var x_9 : f32;
    if(!((abs(x_8)) < 3.99999993722699776e+18f))
    {
        var _S539 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(2));
        x_9 = 0.0f;
    }
    else
    {
        x_9 = x_8;
    }
    var u_9 : f32 = abs(x_9);
    var h_6 : f32 = floor(u_9 * 2.32830643653869629e-10f);
    var lo_3 : u32 = u32(u_9 - h_6 * 4.294967296e+09f);
    var hi_3 : u32 = u32(h_6);
    var lo_4 : u32;
    var hi_4 : u32;
    if(x_9 < 0.0f)
    {
        var lo_5 : u32 = ~lo_3 + u32(1);
        var _S540 : u32 = ~hi_3;
        if(lo_5 == u32(0))
        {
            lo_4 = u32(1);
        }
        else
        {
            lo_4 = u32(0);
        }
        var _S541 : u32 = _S540 + lo_4;
        lo_4 = lo_5;
        hi_4 = _S541;
    }
    else
    {
        lo_4 = lo_3;
        hi_4 = hi_3;
    }
    var old_1 : u32 = atomicAdd(&(atom_0[at_22]), lo_4);
    var carry_1 : u32;
    if((old_1 + lo_4) < old_1)
    {
        carry_1 = u32(1);
    }
    else
    {
        carry_1 = u32(0);
    }
    var hi_5 : u32 = hi_4 + carry_1;
    if(hi_5 != u32(0))
    {
        var _S542 : u32 = atomicAdd(&(atom_0[at_22 + u32(1)]), hi_5);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_sum(@builtin(global_invocation_id) id_40 : vec3<u32>)
{
    var k_43 : u32 = id_40.x;
    if(k_43 >= (params_0.chunk_count_0))
    {
        return;
    }
    var slot_22 : u32 = body_of_0(k_43);
    var q_37 : Quat_0;
    var origin_15 : vec3<f32>;
    structure_pose_5(slot_22, u32(7) * slot_22, &(q_37), &(origin_15));
    var qi_0 : Quat_0 = conj_0(q_37);
    var c0_3 : vec4<f32> = chunks_0[u32(4) * k_43];
    var _S543 : u32 = l_vec_0() + u32(2) * k_43;
    var f_11 : vec3<f32> = rotate_0(qi_0, loads_0[_S543].xyz) + vec3<f32>(c0_3.w) * rotate_0(qi_0, vec3<f32>(params_0.gx_0, params_0.gy_0, params_0.gz_0));
    var t_13 : vec3<f32> = rotate_0(qi_0, loads_0[_S543 + u32(1)].xyz);
    var _S544 : u32 = lp_f_0(k_43);
    lp_0[_S544] = vec4<f32>(f_11, 0.0f);
    lp_0[_S544 + u32(1)] = vec4<f32>(t_13, 0.0f);
    var _S545 : vec3<f32> = t_13 + cross(c0_3.xyz - frames_0[u32(2) * slot_22].xyz, f_11);
    var at_23 : u32 = a_lp_0(slot_22);
    var a_12 : u32 = u32(0);
    loop
    {
        if(a_12 < u32(3))
        {
        }
        else
        {
            break;
        }
        var _S546 : u32 = u32(2) * a_12;
        add64w_0(at_23 + _S546, f_11[a_12], params_0.lp_scale_0);
        add64w_0(at_23 + u32(6) + _S546, _S545[a_12], params_0.lp_scale_0);
        a_12 = a_12 + u32(1);
    }
    var _S547 : u32 = atomicMin(&(atom_0[at_23 + u32(12)]), k_43);
    if(((info_0[k_43] & (u32(1)))) != u32(0))
    {
        atomicStore(&(atom_0[at_23 + u32(13)]), u32(1));
    }
    return;
}

fn read64w3_0( at_24 : u32,  scale_3 : f32) -> vec3<f32>
{
    var _S548 : f32 = read64_0(at_24, scale_3);
    var _S549 : f32 = read64_0(at_24 + u32(2), scale_3);
    var _S550 : f32 = read64_0(at_24 + u32(4), scale_3);
    return vec3<f32>(_S548, _S549, _S550);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_relief(@builtin(global_invocation_id) id_41 : vec3<u32>)
{
    var k_44 : u32 = id_41.x;
    if(k_44 >= (params_0.chunk_count_0))
    {
        return;
    }
    var slot_23 : u32 = body_of_0(k_44);
    var at_25 : u32 = a_lp_0(slot_23);
    var _S551 : u32 = atomicLoad(&(atom_0[at_25 + u32(13)]));
    var supported_0 : bool = _S551 != u32(0);
    var fixed_1 : bool;
    if(((info_0[k_44] & (u32(1)))) != u32(0))
    {
        fixed_1 = true;
    }
    else
    {
        if(!supported_0)
        {
            var _S552 : u32 = atomicLoad(&(atom_0[at_25 + u32(12)]));
            fixed_1 = _S552 == k_44;
        }
        else
        {
            fixed_1 = false;
        }
    }
    var _S553 : u32 = lp_f_0(k_44);
    var f_12 : vec4<f32> = lp_0[_S553];
    var _S554 : u32 = _S553 + u32(1);
    var t_14 : vec4<f32> = lp_0[_S554];
    var b_67 : u32 = u32(7) * slot_23;
    var inv_mass_6 : f32 = bodies_0[b_67].w;
    var _S555 : bool;
    if(!supported_0)
    {
        _S555 = inv_mass_6 > 0.0f;
    }
    else
    {
        _S555 = false;
    }
    if(_S555)
    {
        var force_3 : vec3<f32> = read64w3_0(at_25, params_0.lp_scale_0);
        var moment_0 : vec3<f32> = read64w3_0(at_25 + u32(6), params_0.lp_scale_0);
        var _S556 : u32 = u32(2) * slot_23;
        var p_20 : Quat_0 = quat_of_0(frames_0[_S556 + u32(1)]);
        var alpha_0 : vec3<f32> = rotate_0(p_20, bodies_0[b_67 + u32(2)].xyz * rotate_0(conj_0(p_20), moment_0));
        var _S557 : u32 = u32(4) * k_44;
        var c0_4 : vec4<f32> = chunks_0[_S557];
        var c1_2 : vec4<f32> = chunks_0[_S557 + u32(1)];
        var c2_3 : vec4<f32> = chunks_0[_S557 + u32(2)];
        var _S558 : vec3<f32> = f_12.xyz - vec3<f32>(c0_4.w) * (force_3 * vec3<f32>(inv_mass_6) + cross(alpha_0, c0_4.xyz - frames_0[_S556].xyz));
        f_12.x = _S558.x;
        f_12.y = _S558.y;
        f_12.z = _S558.z;
        var _S559 : f32 = alpha_0.x;
        var _S560 : f32 = c1_2.w;
        var _S561 : f32 = alpha_0.y;
        var _S562 : f32 = c2_3.x;
        var _S563 : f32 = alpha_0.z;
        var _S564 : f32 = c2_3.y;
        var _S565 : vec3<f32> = t_14.xyz - vec3<f32>(c1_2.x * _S559 + _S560 * _S561 + _S562 * _S563, _S560 * _S559 + c1_2.y * _S561 + _S564 * _S563, _S562 * _S559 + _S564 * _S561 + c1_2.z * _S563);
        t_14.x = _S565.x;
        t_14.y = _S565.y;
        t_14.z = _S565.z;
    }
    var _S566 : f32;
    if(fixed_1)
    {
        _S566 = 1.0f;
    }
    else
    {
        _S566 = 0.0f;
    }
    f_12[i32(3)] = _S566;
    lp_0[_S553] = f_12;
    lp_0[_S554] = t_14;
    return;
}

fn adj_bond_0( at_26 : u32) -> u32
{
    return (bitcast<u32>((ext_0[params_0.ext_adj_0 + at_26 / u32(4)][at_26 % u32(4)])));
}

fn lp_intact_0( k_45 : u32) -> u32
{
    var range_0 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * k_45];
    var _S567 : u32 = (bitcast<u32>((range_0.x)));
    var _S568 : u32 = (bitcast<u32>((range_0.y)));
    var e_5 : u32 = u32(0);
    var intact_0 : u32 = u32(0);
    loop
    {
        if(e_5 < _S568)
        {
        }
        else
        {
            break;
        }
        var _S569 : u32;
        if(work_0[w_alive_0() + adj_bond_0(_S567 + e_5)] != u32(0))
        {
            _S569 = u32(1);
        }
        else
        {
            _S569 = u32(0);
        }
        var intact_1 : u32 = intact_0 + _S569;
        e_5 = e_5 + u32(1);
        intact_0 = intact_1;
    }
    return intact_0;
}

fn lp_l_0( k_46 : u32) -> u32
{
    return u32(22) * k_46 + u32(8);
}

struct JointBond_0
{
     geom0_0 : vec4<f32>,
     geom1_0 : vec4<f32>,
     stiff0_0 : vec4<f32>,
     stiff1_0 : vec4<f32>,
     rebar0_0 : vec4<f32>,
     rebar1_0 : vec4<f32>,
     ids_3 : vec4<u32>,
};

struct LpBond_0
{
     centroid_0 : vec3<f32>,
     n_6 : vec3<f32>,
     t1_2 : vec3<f32>,
     t2_0 : vec3<f32>,
     law_0 : JointBond_0,
};

fn lp_bond_0( i_19 : u32) -> LpBond_0
{
    var o_9 : u32 = u32(10) * i_19;
    var b_68 : LpBond_0;
    b_68.centroid_0 = ext_0[o_9].xyz;
    var _S570 : vec3<f32> = ext_0[o_9 + u32(1)].xyz;
    b_68.n_6 = _S570;
    var _S571 : vec3<f32> = ext_0[o_9 + u32(2)].xyz;
    b_68.t1_2 = _S571;
    b_68.t2_0 = cross(_S570, _S571);
    b_68.law_0.geom0_0 = ext_0[o_9 + u32(3)];
    b_68.law_0.geom1_0 = ext_0[o_9 + u32(4)];
    b_68.law_0.stiff0_0 = ext_0[o_9 + u32(5)];
    b_68.law_0.stiff1_0 = ext_0[o_9 + u32(6)];
    b_68.law_0.rebar0_0 = ext_0[o_9 + u32(7)];
    b_68.law_0.rebar1_0 = ext_0[o_9 + u32(8)];
    b_68.law_0.ids_3 = (bitcast<vec4<u32>>((ext_0[o_9 + u32(9)])));
    return b_68;
}

fn tri_0( i_20 : u32,  j_8 : u32) -> u32
{
    return i_20 * (i_20 + u32(1)) / u32(2) + j_8;
}

fn lp_factor_shifted_0( k_47 : u32,  d_26 : array<array<f32, i32(6)>, i32(6)>,  intact_2 : u32) -> bool
{
    var j2_0 : u32;
    var s_13 : f32;
    var s_14 : f32;
    var _S572 : f32 = max(d_26[i32(0)][i32(0)], max(d_26[i32(1)][i32(1)], d_26[i32(2)][i32(2)]));
    var _S573 : f32 = max(d_26[i32(3)][i32(3)], max(d_26[i32(4)][i32(4)], d_26[i32(5)][i32(5)]));
    var ok_0 : bool;
    if(!(_S572 > 0.0f))
    {
        ok_0 = true;
    }
    else
    {
        ok_0 = !(_S573 > 0.0f);
    }
    if(ok_0)
    {
        return false;
    }
    var attempt_0 : u32 = u32(0);
    var shift_0 : f32 = 9.99999997475242708e-07f;
    loop
    {
        if(attempt_0 < u32(4))
        {
        }
        else
        {
            break;
        }
        var l_1 : array<f32, i32(21)>;
        var z0_0 : u32 = u32(0);
        loop
        {
            if(z0_0 < u32(21))
            {
            }
            else
            {
                break;
            }
            l_1[z0_0] = 0.0f;
            z0_0 = z0_0 + u32(1);
        }
        ok_0 = true;
        var i2_0 : u32 = u32(0);
        loop
        {
            if(i2_0 < u32(6))
            {
            }
            else
            {
                break;
            }
            var ok_1 : bool = ok_0;
            j2_0 = u32(0);
            loop
            {
                if(j2_0 <= i2_0)
                {
                }
                else
                {
                    break;
                }
                var _S574 : u32 = i2_0;
                var _S575 : u32 = j2_0;
                var _S576 : bool = i2_0 == j2_0;
                if(_S576)
                {
                    if(i2_0 < u32(3))
                    {
                        s_13 = _S572;
                    }
                    else
                    {
                        s_13 = _S573;
                    }
                    s_13 = d_26[_S574][_S575] + shift_0 * s_13;
                }
                else
                {
                    s_13 = d_26[_S574][_S575];
                }
                var p3_0 : u32 = u32(0);
                s_14 = s_13;
                loop
                {
                    if(p3_0 < j2_0)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var s_15 : f32 = s_14 - l_1[tri_0(i2_0, p3_0)] * l_1[tri_0(j2_0, p3_0)];
                    p3_0 = p3_0 + u32(1);
                    s_14 = s_15;
                }
                if(_S576)
                {
                    var _S577 : bool;
                    if(ok_1)
                    {
                        _S577 = s_14 > 0.0f;
                    }
                    else
                    {
                        _S577 = false;
                    }
                    l_1[tri_0(i2_0, i2_0)] = sqrt(max(s_14, 1.00000000317107685e-30f));
                    ok_1 = _S577;
                }
                else
                {
                    l_1[tri_0(i2_0, j2_0)] = s_14 / l_1[tri_0(j2_0, j2_0)];
                }
                j2_0 = j2_0 + u32(1);
            }
            var _S578 : u32 = i2_0 + u32(1);
            ok_0 = ok_1;
            i2_0 = _S578;
        }
        if(ok_0)
        {
            j2_0 = u32(0);
            loop
            {
                if(j2_0 < u32(6))
                {
                }
                else
                {
                    break;
                }
                var _S579 : u32 = u32(4) * j2_0;
                var _S580 : f32 = l_1[_S579];
                var _S581 : u32 = _S579 + u32(1);
                if(_S581 < u32(21))
                {
                    shift_0 = l_1[_S581];
                }
                else
                {
                    shift_0 = 0.0f;
                }
                var _S582 : u32 = _S579 + u32(2);
                if(_S582 < u32(21))
                {
                    s_13 = l_1[_S582];
                }
                else
                {
                    s_13 = 0.0f;
                }
                if(j2_0 == u32(5))
                {
                    s_14 = (bitcast<f32>((intact_2 + u32(1))));
                }
                else
                {
                    s_14 = l_1[_S579 + u32(3)];
                }
                lp_0[lp_l_0(k_47) + j2_0] = vec4<f32>(_S580, shift_0, s_13, s_14);
                j2_0 = j2_0 + u32(1);
            }
            return true;
        }
        var shift_1 : f32 = shift_0 * 10.0f;
        attempt_0 = attempt_0 + u32(1);
        shift_0 = shift_1;
    }
    return false;
}

fn lp_factor_0( k_48 : u32) -> bool
{
    var q_38 : u32;
    var a_13 : u32;
    var p2_0 : u32;
    var q2_0 : u32;
    var a2_0 : u32;
    var s_16 : f32;
    var intact_3 : u32 = lp_intact_0(k_48);
    var _S583 : u32 = lp_l_0(k_48);
    var _S584 : u32 = intact_3 + u32(1);
    if((bitcast<u32>((lp_0[_S583 + u32(5)].w))) == _S584)
    {
        return true;
    }
    var d_27 : array<array<f32, i32(6)>, i32(6)>;
    var p_21 : u32 = u32(0);
    loop
    {
        if(p_21 < u32(6))
        {
        }
        else
        {
            break;
        }
        q_38 = u32(0);
        loop
        {
            if(q_38 < u32(6))
            {
            }
            else
            {
                break;
            }
            d_27[p_21][q_38] = 0.0f;
            q_38 = q_38 + u32(1);
        }
        p_21 = p_21 + u32(1);
    }
    var _S585 : u32 = u32(4) * k_48;
    var range_1 : vec4<f32> = ext_0[params_0.ext_chunks_0 + _S585];
    var _S586 : u32 = (bitcast<u32>((range_1.x)));
    var _S587 : u32 = (bitcast<u32>((range_1.y)));
    q_38 = u32(0);
    loop
    {
        if(q_38 < _S587)
        {
        }
        else
        {
            break;
        }
        var i_21 : u32 = adj_bond_0(_S586 + q_38);
        if(work_0[w_alive_0() + i_21] == u32(0))
        {
            q_38 = q_38 + u32(1);
            continue;
        }
        var b_69 : LpBond_0 = lp_bond_0(i_21);
        var _S588 : vec3<f32> = b_69.centroid_0 - chunks_0[_S585].xyz;
        var _S589 : f32 = b_69.law_0.stiff0_0.y;
        var _S590 : array<f32, i32(6)> = array<f32, i32(6)>( _S589, _S589, b_69.law_0.stiff0_0.x, b_69.law_0.stiff0_0.z, b_69.law_0.stiff0_0.w, b_69.law_0.stiff1_0.x );
        var _S591 : array<vec3<f32>, i32(3)> = array<vec3<f32>, i32(3)>( b_69.t1_2, b_69.t2_0, b_69.n_6 );
        var j_9 : array<array<f32, i32(6)>, i32(6)>;
        a_13 = u32(0);
        loop
        {
            if(a_13 < u32(3))
            {
            }
            else
            {
                break;
            }
            var c_25 : vec3<f32> = cross(_S588, _S591[a_13]);
            var _S592 : f32 = _S591[a_13].x;
            j_9[a_13][i32(0)] = _S592;
            var _S593 : f32 = _S591[a_13].y;
            j_9[a_13][i32(1)] = _S593;
            var _S594 : f32 = _S591[a_13].z;
            j_9[a_13][i32(2)] = _S594;
            j_9[a_13][i32(3)] = c_25.x;
            j_9[a_13][i32(4)] = c_25.y;
            j_9[a_13][i32(5)] = c_25.z;
            j_9[u32(3) + a_13][i32(0)] = 0.0f;
            j_9[u32(3) + a_13][i32(1)] = 0.0f;
            j_9[u32(3) + a_13][i32(2)] = 0.0f;
            j_9[u32(3) + a_13][i32(3)] = _S592;
            j_9[u32(3) + a_13][i32(4)] = _S593;
            j_9[u32(3) + a_13][i32(5)] = _S594;
            a_13 = a_13 + u32(1);
        }
        p2_0 = u32(0);
        loop
        {
            if(p2_0 < u32(6))
            {
            }
            else
            {
                break;
            }
            q2_0 = u32(0);
            loop
            {
                if(q2_0 < u32(6))
                {
                }
                else
                {
                    break;
                }
                a2_0 = u32(0);
                s_16 = 0.0f;
                loop
                {
                    if(a2_0 < u32(6))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var s_17 : f32 = s_16 + j_9[a2_0][p2_0] * _S590[a2_0] * j_9[a2_0][q2_0];
                    a2_0 = a2_0 + u32(1);
                    s_16 = s_17;
                }
                d_27[p2_0][q2_0] = d_27[p2_0][q2_0] + s_16;
                q2_0 = q2_0 + u32(1);
            }
            p2_0 = p2_0 + u32(1);
        }
        q_38 = q_38 + u32(1);
    }
    var l_2 : array<f32, i32(21)>;
    a_13 = u32(0);
    loop
    {
        if(a_13 < u32(21))
        {
        }
        else
        {
            break;
        }
        l_2[a_13] = 0.0f;
        a_13 = a_13 + u32(1);
    }
    var ok_2 : bool = true;
    p2_0 = u32(0);
    loop
    {
        if(p2_0 < u32(6))
        {
        }
        else
        {
            break;
        }
        var ok_3 : bool = ok_2;
        q2_0 = u32(0);
        loop
        {
            if(q2_0 <= p2_0)
            {
            }
            else
            {
                break;
            }
            a2_0 = u32(0);
            s_16 = d_27[p2_0][q2_0];
            loop
            {
                if(a2_0 < q2_0)
                {
                }
                else
                {
                    break;
                }
                var s_18 : f32 = s_16 - l_2[tri_0(p2_0, a2_0)] * l_2[tri_0(q2_0, a2_0)];
                a2_0 = a2_0 + u32(1);
                s_16 = s_18;
            }
            if(p2_0 == q2_0)
            {
                var _S595 : bool;
                if(ok_3)
                {
                    _S595 = s_16 > 0.0f;
                }
                else
                {
                    _S595 = false;
                }
                l_2[tri_0(p2_0, p2_0)] = sqrt(max(s_16, 1.00000000317107685e-30f));
                ok_3 = _S595;
            }
            else
            {
                l_2[tri_0(p2_0, q2_0)] = s_16 / l_2[tri_0(q2_0, q2_0)];
            }
            q2_0 = q2_0 + u32(1);
        }
        var _S596 : u32 = p2_0 + u32(1);
        ok_2 = ok_3;
        p2_0 = _S596;
    }
    if(!ok_2)
    {
        var _S597 : bool = lp_factor_shifted_0(k_48, d_27, intact_3);
        return _S597;
    }
    q2_0 = u32(0);
    loop
    {
        if(q2_0 < u32(6))
        {
        }
        else
        {
            break;
        }
        var _S598 : u32 = u32(4) * q2_0;
        var _S599 : f32 = l_2[_S598];
        var _S600 : u32 = _S598 + u32(1);
        if(_S600 < u32(21))
        {
            s_16 = l_2[_S600];
        }
        else
        {
            s_16 = 0.0f;
        }
        var _S601 : u32 = _S598 + u32(2);
        var _S602 : f32;
        if(_S601 < u32(21))
        {
            _S602 = l_2[_S601];
        }
        else
        {
            _S602 = 0.0f;
        }
        var _S603 : f32;
        if(q2_0 == u32(5))
        {
            _S603 = (bitcast<f32>((_S584)));
        }
        else
        {
            _S603 = l_2[_S598 + u32(3)];
        }
        lp_0[_S583 + q2_0] = vec4<f32>(_S599, s_16, _S602, _S603);
        q2_0 = q2_0 + u32(1);
    }
    return true;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_block(@builtin(global_invocation_id) id_42 : vec3<u32>)
{
    var k_49 : u32 = id_42.x;
    var _S604 : bool;
    if(k_49 >= (params_0.chunk_count_0))
    {
        _S604 = true;
    }
    else
    {
        _S604 = (lp_0[lp_f_0(k_49)].w) != 0.0f;
    }
    if(_S604)
    {
        return;
    }
    var _S605 : bool = lp_factor_0(k_49);
    if(!_S605)
    {
        lp_0[lp_f_0(k_49)][i32(3)] = 1.0f;
        var _S606 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(64));
    }
    return;
}

fn st_x_0( k_50 : u32,  state_1 : u32,  copy_0 : u32) -> u32
{
    return u32(22) * k_50 + state_1 + u32(2) * copy_0;
}

fn st_d_0( k_51 : u32,  state_2 : u32) -> u32
{
    return u32(22) * k_51 + state_2 + u32(4);
}

fn lp_side_0( i_22 : u32) -> vec4<f32>
{
    return ext_0[params_0.ext_sides_0 + i_22];
}

fn st_sweep_0( k_52 : u32,  state_3 : u32,  from_2 : u32,  c1_3 : f32,  c2_4 : f32)
{
    var ka_0 : u32;
    var kb_0 : u32;
    var s_19 : f32;
    var to_1 : u32 = u32(1) - from_2;
    var _S607 : u32 = st_x_0(k_52, state_3, from_2);
    var x0_0 : vec4<f32> = lp_0[_S607];
    var x1_0 : vec4<f32> = lp_0[_S607 + u32(1)];
    var _S608 : u32 = st_f_0(k_52, state_3);
    var f_13 : vec4<f32> = lp_0[_S608];
    if((lp_0[_S608].w) != 0.0f)
    {
        var _S609 : u32 = st_x_0(k_52, state_3, to_1);
        lp_0[_S609] = x0_0;
        lp_0[_S609 + u32(1)] = x1_0;
        var _S610 : u32 = st_d_0(k_52, state_3);
        var _S611 : vec4<f32> = vec4<f32>(0.0f);
        lp_0[_S610] = _S611;
        lp_0[_S610 + u32(1)] = _S611;
        return;
    }
    var _S612 : f32 = f_13.y;
    var _S613 : f32 = f_13.z;
    var r_25 : array<f32, i32(6)>;
    r_25[i32(0)] = f_13.x;
    r_25[i32(1)] = _S612;
    r_25[i32(2)] = _S613;
    r_25[i32(3)] = 0.0f;
    r_25[i32(4)] = 0.0f;
    r_25[i32(5)] = 0.0f;
    var t_15 : vec3<f32> = lp_0[_S608 + u32(1)].xyz;
    r_25[i32(3)] = t_15.x;
    r_25[i32(4)] = t_15.y;
    r_25[i32(5)] = t_15.z;
    var range_2 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * k_52];
    var _S614 : u32 = (bitcast<u32>((range_2.x)));
    var _S615 : u32 = (bitcast<u32>((range_2.y)));
    var e_6 : u32 = u32(0);
    loop
    {
        if(e_6 < _S615)
        {
        }
        else
        {
            break;
        }
        var _S616 : u32 = u32(5) * (_S614 + e_6);
        var s0_4 : vec4<f32> = lp_side_0(_S616);
        if(work_0[w_alive_0() + (bitcast<u32>((s0_4.w)))] == u32(0))
        {
            e_6 = e_6 + u32(1);
            continue;
        }
        var s1_5 : vec4<f32> = lp_side_0(_S616 + u32(1));
        var s2_0 : vec4<f32> = lp_side_0(_S616 + u32(2));
        var s3_0 : vec4<f32> = lp_side_0(_S616 + u32(3));
        var s4_0 : vec4<f32> = lp_side_0(_S616 + u32(4));
        var first_side_0 : bool = (s4_0.w) != 0.0f;
        if(first_side_0)
        {
            ka_0 = k_52;
        }
        else
        {
            ka_0 = (bitcast<u32>((s1_5.w)));
        }
        if(first_side_0)
        {
            kb_0 = (bitcast<u32>((s1_5.w)));
        }
        else
        {
            kb_0 = k_52;
        }
        var ra_1 : vec3<f32> = s0_4.xyz;
        var rb_1 : vec3<f32> = s1_5.xyz;
        var t1_3 : vec3<f32> = s2_0.xyz;
        var n_7 : vec3<f32> = s3_0.xyz;
        var t2_1 : vec3<f32> = cross(n_7, t1_3);
        var _S617 : u32 = st_x_0(ka_0, state_3, from_2);
        var _S618 : u32 = st_x_0(kb_0, state_3, from_2);
        var _S619 : vec3<f32> = lp_0[_S618 + u32(1)].xyz;
        var _S620 : vec3<f32> = lp_0[_S617 + u32(1)].xyz;
        var delta_0 : vec3<f32> = lp_0[_S618].xyz + cross(_S619, rb_1) - (lp_0[_S617].xyz + cross(_S620, ra_1));
        var phi_0 : vec3<f32> = _S619 - _S620;
        var _S621 : f32 = s2_0.w;
        var fb_0 : vec3<f32> = t1_3 * vec3<f32>((_S621 * dot(delta_0, t1_3))) + t2_1 * vec3<f32>((_S621 * dot(delta_0, t2_1))) + n_7 * vec3<f32>((s3_0.w * dot(delta_0, n_7)));
        var mb_0 : vec3<f32> = t1_3 * vec3<f32>((s4_0.x * dot(phi_0, t1_3))) + t2_1 * vec3<f32>((s4_0.y * dot(phi_0, t2_1))) + n_7 * vec3<f32>((s4_0.z * dot(phi_0, n_7)));
        var arm_0 : vec3<f32>;
        if(first_side_0)
        {
            arm_0 = ra_1;
        }
        else
        {
            arm_0 = rb_1;
        }
        var lf_0 : vec3<f32>;
        if(first_side_0)
        {
            lf_0 = fb_0;
        }
        else
        {
            lf_0 = (vec3<f32>(0) - fb_0);
        }
        var _S622 : vec3<f32>;
        if(first_side_0)
        {
            _S622 = mb_0;
        }
        else
        {
            _S622 = (vec3<f32>(0) - mb_0);
        }
        var lm_0 : vec3<f32> = _S622 + cross(arm_0, lf_0);
        r_25[i32(0)] = r_25[i32(0)] + lf_0.x;
        r_25[i32(1)] = r_25[i32(1)] + lf_0.y;
        r_25[i32(2)] = r_25[i32(2)] + lf_0.z;
        r_25[i32(3)] = r_25[i32(3)] + lm_0.x;
        r_25[i32(4)] = r_25[i32(4)] + lm_0.y;
        r_25[i32(5)] = r_25[i32(5)] + lm_0.z;
        e_6 = e_6 + u32(1);
    }
    var l_3 : array<f32, i32(21)>;
    ka_0 = u32(0);
    loop
    {
        if(ka_0 < u32(21))
        {
        }
        else
        {
            break;
        }
        l_3[ka_0] = 0.0f;
        ka_0 = ka_0 + u32(1);
    }
    kb_0 = u32(0);
    loop
    {
        if(kb_0 < u32(6))
        {
        }
        else
        {
            break;
        }
        var v_15 : vec4<f32> = lp_0[lp_l_0(k_52) + kb_0];
        var _S623 : u32 = u32(4) * kb_0;
        l_3[_S623] = lp_0[lp_l_0(k_52) + kb_0].x;
        var _S624 : u32 = _S623 + u32(1);
        if(_S624 < u32(21))
        {
            l_3[_S624] = v_15.y;
        }
        var _S625 : u32 = _S623 + u32(2);
        if(_S625 < u32(21))
        {
            l_3[_S625] = v_15.z;
        }
        var _S626 : u32 = _S623 + u32(3);
        if(_S626 < u32(21))
        {
            l_3[_S626] = v_15.w;
        }
        kb_0 = kb_0 + u32(1);
    }
    var y_3 : array<f32, i32(6)>;
    y_3[i32(0)] = 0.0f;
    y_3[i32(1)] = 0.0f;
    y_3[i32(2)] = 0.0f;
    y_3[i32(3)] = 0.0f;
    y_3[i32(4)] = 0.0f;
    y_3[i32(5)] = 0.0f;
    var i2_1 : u32 = u32(0);
    loop
    {
        if(i2_1 < u32(6))
        {
        }
        else
        {
            break;
        }
        var p_22 : u32 = u32(0);
        s_19 = r_25[i2_1];
        loop
        {
            if(p_22 < i2_1)
            {
            }
            else
            {
                break;
            }
            var s_20 : f32 = s_19 - l_3[tri_0(i2_1, p_22)] * y_3[p_22];
            p_22 = p_22 + u32(1);
            s_19 = s_20;
        }
        y_3[i2_1] = s_19 / l_3[tri_0(i2_1, i2_1)];
        i2_1 = i2_1 + u32(1);
    }
    var z_4 : array<f32, i32(6)>;
    z_4[i32(0)] = 0.0f;
    z_4[i32(1)] = 0.0f;
    z_4[i32(2)] = 0.0f;
    z_4[i32(3)] = 0.0f;
    z_4[i32(4)] = 0.0f;
    z_4[i32(5)] = 0.0f;
    var i3_0 : i32 = i32(5);
    loop
    {
        if(i3_0 >= i32(0))
        {
        }
        else
        {
            break;
        }
        var p2_1 : i32 = i3_0 + i32(1);
        s_19 = y_3[i3_0];
        loop
        {
            if(p2_1 < i32(6))
            {
            }
            else
            {
                break;
            }
            var s_21 : f32 = s_19 - l_3[tri_0(u32(p2_1), u32(i3_0))] * z_4[p2_1];
            p2_1 = p2_1 + i32(1);
            s_19 = s_21;
        }
        var _S627 : u32 = u32(i3_0);
        z_4[i3_0] = s_19 / l_3[tri_0(_S627, _S627)];
        i3_0 = i3_0 - i32(1);
    }
    var _S628 : u32 = st_d_0(k_52, state_3);
    var d0_0 : vec4<f32> = lp_0[_S628];
    var _S629 : u32 = _S628 + u32(1);
    var d1_0 : vec4<f32> = lp_0[_S629];
    var _S630 : vec3<f32> = vec3<f32>(c1_3);
    var _S631 : vec3<f32> = vec3<f32>(c2_4);
    var _S632 : vec3<f32> = _S630 * lp_0[_S628].xyz + _S631 * vec3<f32>(z_4[i32(0)], z_4[i32(1)], z_4[i32(2)]);
    d0_0.x = _S632.x;
    d0_0.y = _S632.y;
    d0_0.z = _S632.z;
    var _S633 : vec3<f32> = _S630 * lp_0[_S629].xyz + _S631 * vec3<f32>(z_4[i32(3)], z_4[i32(4)], z_4[i32(5)]);
    d1_0.x = _S633.x;
    d1_0.y = _S633.y;
    d1_0.z = _S633.z;
    lp_0[_S628] = d0_0;
    lp_0[_S629] = d1_0;
    var _S634 : u32 = st_x_0(k_52, state_3, to_1);
    lp_0[_S634] = vec4<f32>(x0_0.xyz + d0_0.xyz, 0.0f);
    lp_0[_S634 + u32(1)] = vec4<f32>(x1_0.xyz + d1_0.xyz, 0.0f);
    return;
}

fn lp_sweep_0( k_53 : u32,  from_3 : u32)
{
    st_sweep_0(k_53, u32(0), from_3, params_0.lp_c1_0, params_0.lp_c2_0);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_sweep_even(@builtin(global_invocation_id) id_43 : vec3<u32>)
{
    var _S635 : u32 = id_43.x;
    if(_S635 < (params_0.chunk_count_0))
    {
        lp_sweep_0(_S635, u32(0));
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_sweep_odd(@builtin(global_invocation_id) id_44 : vec3<u32>)
{
    var _S636 : u32 = id_44.x;
    if(_S636 < (params_0.chunk_count_0))
    {
        lp_sweep_0(_S636, u32(1));
    }
    return;
}

fn st_force_0( b_70 : LpBond_0,  ka_1 : u32,  kb_1 : u32,  state_4 : u32,  c_26 : u32,  q_lin_0 : ptr<function, vec3<f32>>,  q_ang_0 : ptr<function, vec3<f32>>)
{
    var _S637 : u32 = st_x_0(ka_1, state_4, c_26);
    var _S638 : u32 = st_x_0(kb_1, state_4, c_26);
    var _S639 : vec3<f32> = lp_0[_S638 + u32(1)].xyz;
    var _S640 : vec3<f32> = lp_0[_S637 + u32(1)].xyz;
    var delta_1 : vec3<f32> = lp_0[_S638].xyz + cross(_S639, b_70.centroid_0 - chunks_0[u32(4) * kb_1].xyz) - (lp_0[_S637].xyz + cross(_S640, b_70.centroid_0 - chunks_0[u32(4) * ka_1].xyz));
    var phi_1 : vec3<f32> = _S639 - _S640;
    var kt_0 : f32 = b_70.law_0.stiff1_0.x;
    var _S641 : f32 = b_70.law_0.stiff0_0.y;
    (*q_lin_0) = vec3<f32>(_S641 * dot(delta_1, b_70.t1_2), _S641 * dot(delta_1, b_70.t2_0), b_70.law_0.stiff0_0.x * dot(delta_1, b_70.n_6));
    (*q_ang_0) = vec3<f32>(b_70.law_0.stiff0_0.z * dot(phi_1, b_70.t1_2), b_70.law_0.stiff0_0.w * dot(phi_1, b_70.t2_0), kt_0 * dot(phi_1, b_70.n_6));
    return;
}

fn st_force_1( b_71 : LpBond_0,  ka_2 : u32,  kb_2 : u32,  state_5 : u32,  c_27 : u32,  q_lin_1 : ptr<function, vec3<f32>>,  q_ang_1 : ptr<function, vec3<f32>>)
{
    var _S642 : u32 = st_x_0(ka_2, state_5, c_27);
    var _S643 : u32 = st_x_0(kb_2, state_5, c_27);
    var _S644 : vec3<f32> = lp_0[_S643 + u32(1)].xyz;
    var _S645 : vec3<f32> = lp_0[_S642 + u32(1)].xyz;
    var delta_2 : vec3<f32> = lp_0[_S643].xyz + cross(_S644, b_71.centroid_0 - chunks_0[u32(4) * kb_2].xyz) - (lp_0[_S642].xyz + cross(_S645, b_71.centroid_0 - chunks_0[u32(4) * ka_2].xyz));
    var phi_2 : vec3<f32> = _S644 - _S645;
    var kt_1 : f32 = b_71.law_0.stiff1_0.x;
    var _S646 : f32 = b_71.law_0.stiff0_0.y;
    (*q_lin_1) = vec3<f32>(_S646 * dot(delta_2, b_71.t1_2), _S646 * dot(delta_2, b_71.t2_0), b_71.law_0.stiff0_0.x * dot(delta_2, b_71.n_6));
    (*q_ang_1) = vec3<f32>(b_71.law_0.stiff0_0.z * dot(phi_2, b_71.t1_2), b_71.law_0.stiff0_0.w * dot(phi_2, b_71.t2_0), kt_1 * dot(phi_2, b_71.n_6));
    return;
}

fn st_force_2( b_72 : LpBond_0,  ka_3 : u32,  kb_3 : u32,  state_6 : u32,  c_28 : u32,  q_lin_2 : ptr<function, vec3<f32>>,  q_ang_2 : ptr<function, vec3<f32>>)
{
    var _S647 : u32 = st_x_0(ka_3, state_6, c_28);
    var _S648 : u32 = st_x_0(kb_3, state_6, c_28);
    var _S649 : vec3<f32> = lp_0[_S648 + u32(1)].xyz;
    var _S650 : vec3<f32> = lp_0[_S647 + u32(1)].xyz;
    var delta_3 : vec3<f32> = lp_0[_S648].xyz + cross(_S649, b_72.centroid_0 - chunks_0[u32(4) * kb_3].xyz) - (lp_0[_S647].xyz + cross(_S650, b_72.centroid_0 - chunks_0[u32(4) * ka_3].xyz));
    var phi_3 : vec3<f32> = _S649 - _S650;
    var kt_2 : f32 = b_72.law_0.stiff1_0.x;
    var _S651 : f32 = b_72.law_0.stiff0_0.y;
    (*q_lin_2) = vec3<f32>(_S651 * dot(delta_3, b_72.t1_2), _S651 * dot(delta_3, b_72.t2_0), b_72.law_0.stiff0_0.x * dot(delta_3, b_72.n_6));
    (*q_ang_2) = vec3<f32>(b_72.law_0.stiff0_0.z * dot(phi_3, b_72.t1_2), b_72.law_0.stiff0_0.w * dot(phi_3, b_72.t2_0), kt_2 * dot(phi_3, b_72.n_6));
    return;
}

fn st_force_3( b_73 : LpBond_0,  ka_4 : u32,  kb_4 : u32,  state_7 : u32,  c_29 : u32,  q_lin_3 : ptr<function, vec3<f32>>,  q_ang_3 : ptr<function, vec3<f32>>)
{
    var _S652 : u32 = st_x_0(ka_4, state_7, c_29);
    var _S653 : u32 = st_x_0(kb_4, state_7, c_29);
    var _S654 : vec3<f32> = lp_0[_S653 + u32(1)].xyz;
    var _S655 : vec3<f32> = lp_0[_S652 + u32(1)].xyz;
    var delta_4 : vec3<f32> = lp_0[_S653].xyz + cross(_S654, b_73.centroid_0 - chunks_0[u32(4) * kb_4].xyz) - (lp_0[_S652].xyz + cross(_S655, b_73.centroid_0 - chunks_0[u32(4) * ka_4].xyz));
    var phi_4 : vec3<f32> = _S654 - _S655;
    var kt_3 : f32 = b_73.law_0.stiff1_0.x;
    var _S656 : f32 = b_73.law_0.stiff0_0.y;
    (*q_lin_3) = vec3<f32>(_S656 * dot(delta_4, b_73.t1_2), _S656 * dot(delta_4, b_73.t2_0), b_73.law_0.stiff0_0.x * dot(delta_4, b_73.n_6));
    (*q_ang_3) = vec3<f32>(b_73.law_0.stiff0_0.z * dot(phi_4, b_73.t1_2), b_73.law_0.stiff0_0.w * dot(phi_4, b_73.t2_0), kt_3 * dot(phi_4, b_73.n_6));
    return;
}

fn st_force_4( b_74 : LpBond_0,  ka_5 : u32,  kb_5 : u32,  state_8 : u32,  c_30 : u32,  q_lin_4 : ptr<function, vec3<f32>>,  q_ang_4 : ptr<function, vec3<f32>>)
{
    var _S657 : u32 = st_x_0(ka_5, state_8, c_30);
    var _S658 : u32 = st_x_0(kb_5, state_8, c_30);
    var _S659 : vec3<f32> = lp_0[_S658 + u32(1)].xyz;
    var _S660 : vec3<f32> = lp_0[_S657 + u32(1)].xyz;
    var delta_5 : vec3<f32> = lp_0[_S658].xyz + cross(_S659, b_74.centroid_0 - chunks_0[u32(4) * kb_5].xyz) - (lp_0[_S657].xyz + cross(_S660, b_74.centroid_0 - chunks_0[u32(4) * ka_5].xyz));
    var phi_5 : vec3<f32> = _S659 - _S660;
    var kt_4 : f32 = b_74.law_0.stiff1_0.x;
    var _S661 : f32 = b_74.law_0.stiff0_0.y;
    (*q_lin_4) = vec3<f32>(_S661 * dot(delta_5, b_74.t1_2), _S661 * dot(delta_5, b_74.t2_0), b_74.law_0.stiff0_0.x * dot(delta_5, b_74.n_6));
    (*q_ang_4) = vec3<f32>(b_74.law_0.stiff0_0.z * dot(phi_5, b_74.t1_2), b_74.law_0.stiff0_0.w * dot(phi_5, b_74.t2_0), kt_4 * dot(phi_5, b_74.n_6));
    return;
}

fn lp_force_0( b_75 : LpBond_0,  ka_6 : u32,  kb_6 : u32,  c_31 : u32,  q_lin_5 : ptr<function, vec3<f32>>,  q_ang_5 : ptr<function, vec3<f32>>)
{
    st_force_2(b_75, ka_6, kb_6, u32(0), c_31, &((*q_lin_5)), &((*q_ang_5)));
    return;
}

fn lp_force_1( b_76 : LpBond_0,  ka_7 : u32,  kb_7 : u32,  c_32 : u32,  q_lin_6 : ptr<function, vec3<f32>>,  q_ang_6 : ptr<function, vec3<f32>>)
{
    st_force_2(b_76, ka_7, kb_7, u32(0), c_32, &((*q_lin_6)), &((*q_ang_6)));
    return;
}

fn lp_force_2( b_77 : LpBond_0,  ka_8 : u32,  kb_8 : u32,  c_33 : u32,  q_lin_7 : ptr<function, vec3<f32>>,  q_ang_7 : ptr<function, vec3<f32>>)
{
    st_force_3(b_77, ka_8, kb_8, u32(0), c_33, &((*q_lin_7)), &((*q_ang_7)));
    return;
}

fn lp_force_3( b_78 : LpBond_0,  ka_9 : u32,  kb_9 : u32,  c_34 : u32,  q_lin_8 : ptr<function, vec3<f32>>,  q_ang_8 : ptr<function, vec3<f32>>)
{
    st_force_4(b_78, ka_9, kb_9, u32(0), c_34, &((*q_lin_8)), &((*q_ang_8)));
    return;
}

fn fsqrt_0( a_14 : f32) -> f32
{
    return sqrt(a_14);
}

struct Measures_0
{
     tension_0 : f32,
     shear_0 : f32,
     normal_compression_0 : f32,
     compression_0 : f32,
     compressive_force_0 : f32,
};

fn stress_measures_0( b_79 : JointBond_0,  q_lin_9 : vec3<f32>,  q_ang_9 : vec3<f32>) -> Measures_0
{
    var area_0 : f32 = b_79.geom0_0.x;
    var _S662 : f32 = q_lin_9.z;
    var axial_0 : f32 = fdiv_0(_S662, area_0);
    var bending_0 : f32 = fdiv_0(abs(q_ang_9.x), b_79.geom1_0.x) + fdiv_0(abs(q_ang_9.y), b_79.geom1_0.y);
    var _S663 : f32 = q_lin_9.x;
    var _S664 : f32 = q_lin_9.y;
    var shear_1 : f32 = fdiv_0(fsqrt_0(_S663 * _S663 + _S664 * _S664), area_0) + fdiv_0(abs(q_ang_9.z), b_79.geom0_0.w);
    var m_3 : Measures_0;
    m_3.tension_0 = axial_0 + bending_0;
    m_3.shear_0 = shear_1;
    var _S665 : f32 = - axial_0;
    m_3.normal_compression_0 = max(_S665, 0.0f);
    m_3.compression_0 = _S665 + bending_0;
    m_3.compressive_force_0 = max(- _S662, 0.0f);
    return m_3;
}

fn lp_material_0( m_4 : u32) -> JointMaterial_0
{
    var o_10 : u32 = params_0.ext_mat_0 + u32(5) * m_4;
    var j_10 : JointMaterial_0;
    j_10.strength_0 = ext_0[o_10];
    j_10.energy_0 = ext_0[o_10 + u32(1)];
    j_10.dif_0 = ext_0[o_10 + u32(2)];
    j_10.misc_0 = ext_0[o_10 + u32(3)];
    j_10.kind_flags_0 = (bitcast<vec4<u32>>((ext_0[o_10 + u32(4)])));
    return j_10;
}

fn infinity_0() -> f32
{
    return float_bits_0(u32(2139095040));
}

fn failure_indices_0( mat_1 : JointMaterial_0,  b_80 : JointBond_0,  m_5 : Measures_0,  multiplier_0 : f32) -> vec4<f32>
{
    var fc_2 : f32 = mat_1.strength_0.y * multiplier_0;
    var _S666 : f32 = min(mat_1.strength_0.z * multiplier_0 + mat_1.strength_0.w * m_5.normal_compression_0, mat_1.energy_0.x * multiplier_0);
    var idx_0 : vec4<f32>;
    idx_0[i32(0)] = max(fdiv_0(m_5.tension_0, mat_1.strength_0.x * multiplier_0), 0.0f);
    var _S667 : f32;
    if(_S666 > 0.0f)
    {
        _S667 = fdiv_0(m_5.shear_0, _S666);
    }
    else
    {
        _S667 = infinity_0();
    }
    idx_0[i32(1)] = _S667;
    idx_0[i32(2)] = max(fdiv_0(m_5.compression_0, fc_2), 0.0f);
    var _S668 : f32 = b_80.stiff1_0.y;
    if(_S668 > 0.0f)
    {
        _S667 = fdiv_0(m_5.compressive_force_0, _S668);
    }
    else
    {
        _S667 = 0.0f;
    }
    idx_0[i32(3)] = _S667;
    return idx_0;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_breaks(@builtin(global_invocation_id) id_45 : vec3<u32>)
{
    var i_23 : u32 = id_45.x;
    var _S669 : bool;
    if(i_23 >= (params_0.bond_count_0))
    {
        _S669 = true;
    }
    else
    {
        _S669 = work_0[w_alive_0() + i_23] == u32(0);
    }
    if(_S669)
    {
        return;
    }
    var bond_10 : vec4<u32> = bonds_0[i_23];
    var b_81 : LpBond_0 = lp_bond_0(i_23);
    var _S670 : u32 = bond_10.x;
    var q_lin_10 : vec3<f32>;
    var q_ang_10 : vec3<f32>;
    lp_force_3(b_81, _S670, bond_10.y, u32(0), &(q_lin_10), &(q_ang_10));
    var idx_1 : vec4<f32> = failure_indices_0(lp_material_0(b_81.law_0.ids_3.x), b_81.law_0, stress_measures_0(b_81.law_0, q_lin_10, q_ang_10), b_81.law_0.geom1_0.w);
    var _S671 : f32 = max(max(idx_1.x, idx_1.y), max(idx_1.z, idx_1.w));
    var _S672 : u32 = a_counters_0();
    var _S673 : u32 = atomicMax(&(atom_0[_S672 + u32(15)]), (bitcast<u32>((max(_S671, 0.0f)))));
    if(_S671 >= 1.0f)
    {
        work_0[w_alive_0() + i_23] = u32(0);
        var _S674 : u32 = atomicOr(&(atom_0[a_dirty_0() + body_of_0(_S670)]), u32(1));
        var _S675 : u32 = atomicAdd(&(atom_0[_S672]), u32(1));
        var _S676 : u32 = atomicAdd(&(atom_0[_S672 + u32(1)]), u32(1));
        event_broken_0(i_23);
    }
    return;
}

fn lp_view_0( k_54 : u32) -> u32
{
    return u32(22) * params_0.chunk_count_0 + u32(7) * params_0.body_count_0 + k_54;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_view(@builtin(global_invocation_id) id_46 : vec3<u32>)
{
    var k_55 : u32 = id_46.x;
    if(k_55 >= (params_0.chunk_count_0))
    {
        return;
    }
    var range_3 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * k_55];
    var _S677 : u32 = (bitcast<u32>((range_3.x)));
    var _S678 : u32 = (bitcast<u32>((range_3.y)));
    var worst_0 : vec4<f32> = vec4<f32>(0.0f);
    var e_7 : u32 = u32(0);
    loop
    {
        if(e_7 < _S678)
        {
        }
        else
        {
            break;
        }
        var i_24 : u32 = (bitcast<u32>((lp_side_0(u32(5) * (_S677 + e_7)).w)));
        if(work_0[w_alive_0() + i_24] == u32(0))
        {
            e_7 = e_7 + u32(1);
            continue;
        }
        var bond_11 : vec4<u32> = bonds_0[i_24];
        var b_82 : LpBond_0 = lp_bond_0(i_24);
        var q_lin_11 : vec3<f32>;
        var q_ang_11 : vec3<f32>;
        lp_force_3(b_82, bond_11.x, bond_11.y, u32(0), &(q_lin_11), &(q_ang_11));
        worst_0 = max(worst_0, failure_indices_0(lp_material_0(b_82.law_0.ids_3.x), b_82.law_0, stress_measures_0(b_82.law_0, q_lin_11, q_ang_11), b_82.law_0.geom1_0.w));
        e_7 = e_7 + u32(1);
    }
    lp_0[lp_view_0(k_55)] = worst_0;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_first_reset(@builtin(global_invocation_id) id_47 : vec3<u32>)
{
    var _S679 : u32 = id_47.x;
    if(_S679 == u32(0))
    {
        atomicStore(&(atom_0[a_il_cursor_0()]), u32(0));
    }
    if(_S679 < (params_0.shot_count_0))
    {
        atomicStore(&(atom_0[a_first_0(_S679)]), u32(2139095040));
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_first(@builtin(global_invocation_id) id_48 : vec3<u32>)
{
    var b_83 : u32 = id_48.x;
    var _S680 : bool;
    if(b_83 >= (params_0.body_count_0))
    {
        _S680 = true;
    }
    else
    {
        _S680 = (params_0.shot_count_0) == u32(0);
    }
    if(_S680)
    {
        return;
    }
    var shot_11 : u32;
    var _S681 : bool = struck_2(b_83, &(shot_11));
    if(!_S681)
    {
        return;
    }
    var _S682 : u32 = atomicLoad(&(atom_0[a_strike_0() + u32(9) * b_83 + u32(6)]));
    var _S683 : u32 = atomicMin(&(atom_0[a_first_0(shot_11)]), _S682);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_begin(@builtin(global_invocation_id) id_49 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_begin_1(id_49.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_tube_count(@builtin(global_invocation_id) id_50 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_tube_count_1(id_50.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_tube_base(@builtin(global_invocation_id) id_51 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_tube_base_1(id_51.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_tube_collect(@builtin(global_invocation_id) id_52 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_tube_collect_1(id_52.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_run(@builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_id) thread_4 : vec3<u32>)
{
    var b_84 : u32 = group_1.y * u32(65535) + group_1.x;
    var _S684 : bool;
    if((params_0.shot_count_0) > u32(0))
    {
        _S684 = b_84 < (params_0.body_count_0);
    }
    else
    {
        _S684 = false;
    }
    if(_S684)
    {
        il_run_1(b_84, thread_4.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_strike(@builtin(global_invocation_id) id_53 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_strike_1(id_53.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_mark(@builtin(global_invocation_id) id_54 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_mark_1(id_54.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_carry(@builtin(global_invocation_id) id_55 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_carry_1(id_55.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_breaks(@builtin(global_invocation_id) id_56 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_breaks_1(id_56.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_begin(@builtin(global_invocation_id) id_57 : vec3<u32>)
{
    il_begin_0(id_57.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_tube_count(@builtin(global_invocation_id) id_58 : vec3<u32>)
{
    il_tube_count_0(id_58.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_tube_base(@builtin(global_invocation_id) id_59 : vec3<u32>)
{
    il_tube_base_0(id_59.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_tube_collect(@builtin(global_invocation_id) id_60 : vec3<u32>)
{
    il_tube_collect_0(id_60.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_run(@builtin(workgroup_id) group_2 : vec3<u32>, @builtin(local_invocation_id) thread_5 : vec3<u32>)
{
    il_run_0(work_0[w_cs_bodies_0() + group_2.x], thread_5.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_strike(@builtin(global_invocation_id) id_61 : vec3<u32>)
{
    il_strike_0(id_61.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_mark(@builtin(global_invocation_id) id_62 : vec3<u32>)
{
    il_mark_0(id_62.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_carry(@builtin(global_invocation_id) id_63 : vec3<u32>)
{
    il_carry_0(id_63.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_breaks(@builtin(global_invocation_id) id_64 : vec3<u32>)
{
    il_breaks_0(id_64.x);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_cs_begin(@builtin(global_invocation_id) id_65 : vec3<u32>)
{
    var _S685 : u32 = a_counters_0();
    atomicStore(&(atom_0[_S685 + u32(18)]), u32(0));
    atomicStore(&(atom_0[_S685 + u32(19)]), u32(0));
    atomicStore(&(atom_0[a_il_cursor_0()]), u32(0));
    var _S686 : u32 = groups_of_0(cs_rows_0(), u32(64));
    set_args_0(u32(7), _S686);
    return;
}

fn cs_side_1( r_26 : u32,  side_6 : u32,  k_56 : ptr<function, u32>,  s_22 : ptr<function, u32>,  ob_5 : ptr<function, u32>,  co_5 : ptr<function, u32>,  p_23 : ptr<function, vec3<f32>>,  u_10 : ptr<function, vec3<f32>>,  v_16 : ptr<function, f32>,  m_eff_7 : ptr<function, f32>,  t_in_10 : ptr<function, f32>) -> bool
{
    (*t_in_10) = 0.0f;
    (*k_56) = u32(4294967295);
    (*s_22) = u32(4294967295);
    (*ob_5) = u32(4294967295);
    (*co_5) = u32(4294967295);
    var _S687 : vec3<f32> = vec3<f32>(0.0f);
    (*p_23) = _S687;
    (*u_10) = _S687;
    (*v_16) = 0.0f;
    (*m_eff_7) = 0.0f;
    var row_2 : u32 = cs_row_0(r_26);
    var ids_4 : vec4<u32> = (bitcast<vec4<u32>>((engine_contacts_0[row_2])));
    if((ids_4.w) == u32(0))
    {
        return false;
    }
    var _S688 : bool = side_6 == u32(0);
    var cm_1 : u32;
    if(_S688)
    {
        cm_1 = ids_4.x;
    }
    else
    {
        cm_1 = ids_4.y;
    }
    var _S689 : u32;
    if(_S688)
    {
        _S689 = ids_4.y;
    }
    else
    {
        _S689 = ids_4.x;
    }
    (*co_5) = _S689;
    var _S690 : u32 = collider_info_0[u32(2) * cm_1].x;
    (*k_56) = _S690;
    var _S691 : bool;
    if(_S690 == u32(4294967295))
    {
        _S691 = true;
    }
    else
    {
        _S691 = (*k_56) >= (params_0.chunk_count_0);
    }
    if(_S691)
    {
        _S691 = true;
    }
    else
    {
        _S691 = (collider_info_0[u32(2) * (*co_5)].z) != u32(2);
    }
    if(_S691)
    {
        return false;
    }
    (*s_22) = body_of_0((*k_56));
    var _S692 : u32 = (bitcast<u32>((colliders_0[u32(4) * (*co_5)].x)));
    (*ob_5) = _S692;
    if(_S692 == (*s_22))
    {
        _S691 = true;
    }
    else
    {
        _S691 = (*ob_5) >= (params_0.max_bodies_0);
    }
    if(_S691)
    {
        return false;
    }
    var launch_2 : u32 = collider_info_0[u32(2) * (*co_5) + u32(1)].w;
    if(launch_2 != u32(0))
    {
        _S691 = work_0[w_marks_0() + (*k_56)] == launch_2;
    }
    else
    {
        _S691 = false;
    }
    if(_S691)
    {
        return false;
    }
    var bs_1 : u32 = u32(7) * (*s_22);
    var bo_1 : u32 = u32(7) * (*ob_5);
    var inv_o_1 : f32 = bodies_0[bo_1].w;
    if(!(inv_o_1 > 0.0f))
    {
        return false;
    }
    var n_8 : vec3<f32> = engine_contacts_0[row_2 + u32(1)].xyz;
    var _S693 : vec3<f32>;
    if(_S688)
    {
        _S693 = (vec3<f32>(0) - n_8);
    }
    else
    {
        _S693 = n_8;
    }
    (*u_10) = _S693;
    var _S694 : Quat_0 = quat_of_0(bodies_0[bs_1 + u32(1)]);
    if(_S688)
    {
        _S693 = engine_contacts_0[row_2 + u32(2)].xyz;
    }
    else
    {
        _S693 = engine_contacts_0[row_2 + u32(3)].xyz;
    }
    var rs_1 : vec3<f32> = rotate_0(_S694, _S693);
    var _S695 : Quat_0 = quat_of_0(bodies_0[bo_1 + u32(1)]);
    if(_S688)
    {
        _S693 = engine_contacts_0[row_2 + u32(3)].xyz;
    }
    else
    {
        _S693 = engine_contacts_0[row_2 + u32(2)].xyz;
    }
    var ro_1 : vec3<f32> = rotate_0(_S695, _S693);
    var _S696 : vec3<f32> = bodies_0[bs_1].xyz + rs_1;
    (*p_23) = _S696;
    var gap_1 : f32 = dot(_S696 - (bodies_0[bo_1].xyz + ro_1), (*u_10));
    var _S697 : f32 = dot(bodies_0[bo_1 + u32(3)].xyz + cross(bodies_0[bo_1 + u32(4)].xyz, ro_1) - (bodies_0[bs_1 + u32(3)].xyz + cross(bodies_0[bs_1 + u32(4)].xyz, rs_1)), (*u_10));
    (*v_16) = _S697;
    if(!(_S697 > (params_0.strike_speed_0)))
    {
        return false;
    }
    var w_8 : f32 = bodies_0[bs_1].w + cs_angular_0((*s_22), rs_1, (*u_10)) + inv_o_1 + cs_angular_0((*ob_5), ro_1, (*u_10));
    if(!(w_8 > 0.0f))
    {
        return false;
    }
    (*m_eff_7) = 1.0f / w_8;
    (*t_in_10) = clamp(gap_1 / (*v_16), 0.0f, params_0.dt_0);
    return true;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_contacts(@builtin(global_invocation_id) id_66 : vec3<u32>)
{
    var r_27 : u32 = id_66.x;
    if(r_27 >= (cs_rows_0()))
    {
        return;
    }
    var side_7 : u32 = u32(0);
    loop
    {
        if(side_7 < u32(2))
        {
        }
        else
        {
            break;
        }
        var k_57 : u32;
        var s_23 : u32;
        var ob_6 : u32;
        var co_6 : u32;
        var p_24 : vec3<f32>;
        var u_11 : vec3<f32>;
        var v_17 : f32;
        var m_eff_8 : f32;
        var t_in_11 : f32;
        var _S698 : bool = cs_side_1(r_27, side_7, &(k_57), &(s_23), &(ob_6), &(co_6), &(p_24), &(u_11), &(v_17), &(m_eff_8), &(t_in_11));
        if(_S698)
        {
            var _S699 : u32 = atomicMax(&(atom_0[a_cs_0(s_23)]), (bitcast<u32>((m_eff_8 * v_17))));
            var _S700 : u32 = atomicExchange(&(atom_0[a_cs_0(s_23) + u32(8)]), u32(1));
            if(_S700 == u32(0))
            {
                var _S701 : u32 = w_cs_bodies_0();
                var _S702 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(18)]), u32(1));
                work_0[_S701 + _S702] = s_23;
            }
        }
        side_7 = side_7 + u32(1);
    }
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_cs_gate(@builtin(global_invocation_id) id_67 : vec3<u32>)
{
    var struck_3 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(18)]));
    var any_0 : bool = struck_3 > u32(0);
    var _S703 : u32;
    if(any_0)
    {
        var _S704 : u32 = groups_of_0(cs_rows_0(), u32(64));
        _S703 = _S704;
    }
    else
    {
        _S703 = u32(0);
    }
    set_args_0(u32(8), _S703);
    var _S705 : u32 = groups_of_0(struck_3, u32(64));
    set_args_0(u32(9), _S705);
    set_args_0(u32(6), struck_3);
    if(any_0)
    {
        var _S706 : u32 = groups_of_0(params_0.chunk_count_0, u32(64));
        _S703 = _S706;
    }
    else
    {
        _S703 = u32(0);
    }
    set_args_0(u32(10), _S703);
    if(any_0)
    {
        var _S707 : u32 = groups_of_0(params_0.bond_count_0, u32(64));
        _S703 = _S707;
    }
    else
    {
        _S703 = u32(0);
    }
    set_args_0(u32(11), _S703);
    if(any_0)
    {
        var _S708 : u32 = groups_of_0(params_0.body_count_0, u32(64));
        _S703 = _S708;
    }
    else
    {
        _S703 = u32(0);
    }
    set_args_0(u32(12), _S703);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_pick_a(@builtin(global_invocation_id) id_68 : vec3<u32>)
{
    cs_pick_3(id_68.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_pick_b(@builtin(global_invocation_id) id_69 : vec3<u32>)
{
    cs_pick_2(id_69.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_pick_c(@builtin(global_invocation_id) id_70 : vec3<u32>)
{
    cs_pick_1(id_70.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_pick_d(@builtin(global_invocation_id) id_71 : vec3<u32>)
{
    cs_pick_0(id_71.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_record(@builtin(global_invocation_id) id_72 : vec3<u32>)
{
    var _S709 : u32 = id_72.x;
    var _S710 : u32 = a_counters_0();
    var _S711 : u32 = atomicLoad(&(atom_0[_S710 + u32(18)]));
    if(_S709 >= _S711)
    {
        return;
    }
    var s_24 : u32 = work_0[w_cs_bodies_0() + _S709];
    var _S712 : u32 = a_cs_0(work_0[w_cs_bodies_0() + _S709]);
    var _S713 : u32 = atomicLoad(&(atom_0[_S712 + u32(11)]));
    var key_2 : u32 = _S713 - u32(1);
    var k_58 : u32;
    var s2_1 : u32;
    var ob_7 : u32;
    var co_7 : u32;
    var p_25 : vec3<f32>;
    var u_12 : vec3<f32>;
    var v_18 : f32;
    var m_eff_9 : f32;
    var t_in_12 : f32;
    var _S714 : bool = cs_side_1(key_2 / u32(2), key_2 % u32(2), &(k_58), &(s2_1), &(ob_7), &(co_7), &(p_25), &(u_12), &(v_18), &(m_eff_9), &(t_in_12));
    if(!_S714)
    {
        return;
    }
    var other_1 : vec4<u32> = collider_info_0[u32(2) * co_7 + u32(1)];
    var e_o_0 : f32 = (bitcast<f32>((collider_info_0[u32(2) * co_7 + u32(1)].y)));
    var _S715 : f32 = max((bitcast<f32>((collider_info_0[u32(2) * co_7 + u32(1)].z))), 0.00100000004749745f);
    var j_11 : f32 = m_eff_9 * v_18;
    var tau_3 : f32 = hertz_duration_0(m_eff_9, _S715, 1.0f / (1.0f / max(e_o_0, 1.0f) + 1.0f / geometry_0[u32(3) * k_58 + u32(1)].w), v_18);
    var _S716 : u32 = lp_body_0(s_24);
    lp_0[_S716 + u32(2)] = vec4<f32>(from_rubble_0(p_25), 3.14159274101257324f * j_11 / (2.0f * tau_3));
    lp_0[_S716 + u32(3)] = vec4<f32>(from_rubble_0(u_12), v_18);
    lp_0[_S716 + u32(4)] = vec4<f32>(m_eff_9, _S715, e_o_0, (bitcast<f32>((ob_7))));
    lp_0[_S716 + u32(5)] = vec4<f32>((bitcast<f32>((k_58))), j_11 / tau_3, 1.0f / bodies_0[u32(7) * ob_7].w, t_in_12);
    lp_0[_S716 + u32(6)] = vec4<f32>((bitcast<f32>((co_7))), (bitcast<f32>((other_1.w))), tau_3, 0.0f);
    atomicStore(&(atom_0[_S712 + u32(1)]), k_58 + u32(1));
    var _S717 : u32 = atomicAdd(&(atom_0[_S710 + u32(16)]), u32(1));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_hertz(@builtin(global_invocation_id) id_73 : vec3<u32>)
{
    var i_25 : u32 = id_73.x;
    var _S718 : bool;
    if(i_25 >= (params_0.bond_count_0))
    {
        _S718 = true;
    }
    else
    {
        _S718 = work_0[w_alive_0() + i_25] == u32(0);
    }
    if(_S718)
    {
        return;
    }
    var bond_12 : vec4<u32> = bonds_0[i_25];
    var b_85 : u32 = body_of_0(bond_12.x);
    var _S719 : bool = cs_struck_0(b_85);
    if(!_S719)
    {
        return;
    }
    var _S720 : u32 = lp_body_0(b_85);
    if(strike_share_breaks_0(bond_12, lp_0[_S720 + u32(2)].xyz, lp_0[_S720 + u32(5)].y))
    {
        work_0[w_alive_0() + i_25] = u32(0);
        var _S721 : u32 = atomicOr(&(atom_0[a_dirty_0() + b_85]), u32(1));
        var _S722 : u32 = a_counters_0();
        var _S723 : u32 = atomicAdd(&(atom_0[_S722]), u32(1));
        var _S724 : u32 = atomicAdd(&(atom_0[_S722 + u32(1)]), u32(1));
        event_broken_0(i_25);
        var _S725 : u32 = atomicAdd(&(atom_0[_S722 + u32(17)]), u32(1));
    }
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_cs_gate2(@builtin(global_invocation_id) id_74 : vec3<u32>)
{
    var _S726 : u32 = atomicLoad(&(atom_0[a_counters_0()]));
    var _S727 : u32;
    if(_S726 > u32(0))
    {
        var _S728 : u32 = groups_of_0(cs_rows_0(), u32(64));
        _S727 = _S728;
    }
    else
    {
        _S727 = u32(0);
    }
    set_args_0(u32(13), _S727);
    return;
}

fn lp_anchor_0( r_28 : u32,  side_8 : u32) -> u32
{
    return u32(22) * params_0.chunk_count_0 + u32(7) * params_0.body_count_0 + params_0.chunk_count_0 + u32(2) * r_28 + side_8;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_save(@builtin(global_invocation_id) id_75 : vec3<u32>)
{
    var r_29 : u32 = id_75.x;
    if(r_29 >= (cs_rows_0()))
    {
        return;
    }
    var row_3 : u32 = cs_row_0(r_29);
    var _S729 : vec4<u32> = (bitcast<vec4<u32>>((engine_contacts_0[row_3])));
    var side_9 : u32 = u32(0);
    loop
    {
        if(side_9 < u32(2))
        {
        }
        else
        {
            break;
        }
        var _S730 : vec4<f32> = vec4<f32>(0.0f);
        var _S731 : bool = side_9 == u32(0);
        var col_1 : u32;
        if(_S731)
        {
            col_1 = _S729.x;
        }
        else
        {
            col_1 = _S729.y;
        }
        var k_59 : u32;
        if((_S729.w) != u32(0))
        {
            k_59 = collider_info_0[u32(2) * col_1].x;
        }
        else
        {
            k_59 = u32(4294967295);
        }
        var _S732 : bool;
        if(k_59 != u32(4294967295))
        {
            _S732 = k_59 < (params_0.chunk_count_0);
        }
        else
        {
            _S732 = false;
        }
        var _S733 : bool;
        if(_S732)
        {
            var _S734 : bool = dirty_0(body_of_0(k_59));
            _S733 = _S734;
        }
        else
        {
            _S733 = false;
        }
        var saved_0 : vec4<f32>;
        if(_S733)
        {
            var at_27 : u32 = u32(7) * body_of_0(k_59);
            var anchor_0 : vec3<f32>;
            if(_S731)
            {
                anchor_0 = engine_contacts_0[row_3 + u32(2)].xyz;
            }
            else
            {
                anchor_0 = engine_contacts_0[row_3 + u32(3)].xyz;
            }
            saved_0 = vec4<f32>(bodies_0[at_27].xyz + rotate_0(quat_of_0(bodies_0[at_27 + u32(1)]), anchor_0), 1.0f);
        }
        else
        {
            saved_0 = _S730;
        }
        lp_0[lp_anchor_0(r_29, side_9)] = saved_0;
        side_9 = side_9 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_clean(@builtin(global_invocation_id) id_76 : vec3<u32>)
{
    var _S735 : u32 = id_76.x;
    var _S736 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(18)]));
    if(_S735 >= _S736)
    {
        return;
    }
    var _S737 : u32 = a_cs_0(work_0[w_cs_bodies_0() + _S735]);
    var w_9 : u32 = u32(0);
    loop
    {
        if(w_9 < u32(12))
        {
        }
        else
        {
            break;
        }
        atomicStore(&(atom_0[_S737 + w_9]), u32(0));
        w_9 = w_9 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_fix(@builtin(global_invocation_id) id_77 : vec3<u32>)
{
    var r_30 : u32 = id_77.x;
    if(r_30 >= (cs_rows_0()))
    {
        return;
    }
    var row_4 : u32 = cs_row_0(r_30);
    var _S738 : vec4<u32> = (bitcast<vec4<u32>>((engine_contacts_0[row_4])));
    var moved_0 : bool = false;
    var side_10 : u32 = u32(0);
    loop
    {
        if(side_10 < u32(2))
        {
        }
        else
        {
            break;
        }
        var saved_1 : vec4<f32> = lp_0[lp_anchor_0(r_30, side_10)];
        if((lp_0[lp_anchor_0(r_30, side_10)].w) == 0.0f)
        {
            side_10 = side_10 + u32(1);
            continue;
        }
        var col_2 : u32;
        if(side_10 == u32(0))
        {
            col_2 = _S738.x;
        }
        else
        {
            col_2 = _S738.y;
        }
        var at_28 : u32 = u32(7) * (bitcast<u32>((colliders_0[u32(4) * col_2].x)));
        var anchor_1 : vec3<f32> = rotate_0(conj_0(quat_of_0(bodies_0[at_28 + u32(1)])), saved_1.xyz - bodies_0[at_28].xyz);
        engine_contacts_0[row_4 + u32(2) + side_10].x = anchor_1.x;
        engine_contacts_0[row_4 + u32(2) + side_10].y = anchor_1.y;
        engine_contacts_0[row_4 + u32(2) + side_10].z = anchor_1.z;
        moved_0 = true;
        side_10 = side_10 + u32(1);
    }
    if(moved_0)
    {
        engine_contacts_0[row_4 + u32(4)][i32(3)] = 0.0f;
        engine_contacts_0[row_4 + u32(5)][i32(3)] = 0.0f;
        var _S739 : u32 = row_4 + u32(6);
        engine_contacts_0[_S739] = vec4<f32>(1.0f, 1.0f, 0.0f, engine_contacts_0[_S739].w);
        engine_contacts_0[row_4 + u32(7)][i32(1)] = 0.0f;
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_count(@builtin(global_invocation_id) id_78 : vec3<u32>)
{
    var k_60 : u32 = id_78.x;
    if(k_60 >= (params_0.chunk_count_0))
    {
        return;
    }
    var s_25 : u32 = body_of_0(k_60);
    var _S740 : bool = cs_struck_0(s_25);
    if(!_S740)
    {
        return;
    }
    var _S741 : u32 = a_cs_0(s_25);
    var _S742 : u32 = atomicMax(&(atom_0[_S741 + u32(3)]), ~k_60);
    if(((info_0[k_60] & (u32(1)))) != u32(0))
    {
        atomicStore(&(atom_0[_S741 + u32(4)]), u32(1));
    }
    var _S743 : u32 = atomicAdd(&(atom_0[_S741 + u32(5)]), u32(1));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_base(@builtin(global_invocation_id) id_79 : vec3<u32>)
{
    var _S744 : u32 = id_79.x;
    var _S745 : u32 = a_counters_0();
    var _S746 : u32 = atomicLoad(&(atom_0[_S745 + u32(18)]));
    if(_S744 >= _S746)
    {
        return;
    }
    var _S747 : u32 = a_cs_0(work_0[w_cs_bodies_0() + _S744]);
    var _S748 : u32 = atomicLoad(&(atom_0[_S747 + u32(5)]));
    var _S749 : u32 = atomicAdd(&(atom_0[_S745 + u32(19)]), _S748);
    atomicStore(&(atom_0[_S747 + u32(6)]), _S749);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_collect(@builtin(global_invocation_id) id_80 : vec3<u32>)
{
    var k_61 : u32 = id_80.x;
    if(k_61 >= (params_0.chunk_count_0))
    {
        return;
    }
    var s_26 : u32 = body_of_0(k_61);
    var _S750 : bool = cs_struck_0(s_26);
    if(!_S750)
    {
        return;
    }
    var _S751 : u32 = w_cs_list_0();
    var _S752 : u32 = a_cs_0(s_26);
    var _S753 : u32 = atomicLoad(&(atom_0[_S752 + u32(6)]));
    var _S754 : u32 = _S751 + _S753;
    var _S755 : u32 = atomicAdd(&(atom_0[_S752 + u32(7)]), u32(1));
    work_0[_S754 + _S755] = k_61;
    return;
}

fn cs_load_0( k_62 : u32,  s_27 : u32)
{
    var _S756 : u32 = a_cs_0(s_27);
    var _S757 : u32 = atomicLoad(&(atom_0[_S756 + u32(4)]));
    var supported_1 : bool = _S757 != u32(0);
    var fixed_2 : bool;
    if(((info_0[k_62] & (u32(1)))) != u32(0))
    {
        fixed_2 = true;
    }
    else
    {
        if(!supported_1)
        {
            var _S758 : u32 = atomicLoad(&(atom_0[_S756 + u32(3)]));
            fixed_2 = (~_S758) == k_62;
        }
        else
        {
            fixed_2 = false;
        }
    }
    var _S759 : u32 = lp_body_0(s_27);
    var _S760 : u32 = u32(7) * s_27;
    var q_39 : Quat_0;
    var origin_16 : vec3<f32>;
    structure_pose_3(s_27, _S760, &(q_39), &(origin_16));
    var qi_1 : Quat_0 = conj_0(q_39);
    var force_4 : vec3<f32> = rotate_0(qi_1, lp_0[_S759 + u32(3)].xyz * vec3<f32>(lp_0[_S759 + u32(2)].w));
    var contact_22 : vec3<f32> = rotate_0(qi_1, lp_0[_S759 + u32(2)].xyz - origin_16);
    var _S761 : u32 = u32(4) * k_62;
    var c0_5 : vec4<f32> = chunks_0[_S761];
    var _S762 : vec3<f32> = vec3<f32>(0.0f);
    var _S763 : u32 = atomicLoad(&(atom_0[_S756 + u32(1)]));
    var f_14 : vec3<f32>;
    var t_16 : vec3<f32>;
    if(_S763 == (k_62 + u32(1)))
    {
        var _S764 : vec3<f32> = cross(contact_22 - c0_5.xyz, force_4);
        f_14 = force_4;
        t_16 = _S764;
    }
    else
    {
        f_14 = _S762;
        t_16 = _S762;
    }
    var inv_mass_7 : f32 = bodies_0[_S760].w;
    var _S765 : bool;
    if(!supported_1)
    {
        _S765 = inv_mass_7 > 0.0f;
    }
    else
    {
        _S765 = false;
    }
    if(_S765)
    {
        var _S766 : u32 = u32(2) * s_27;
        var com_7 : vec3<f32> = frames_0[_S766].xyz;
        var p_26 : Quat_0 = quat_of_0(frames_0[_S766 + u32(1)]);
        var alpha_1 : vec3<f32> = rotate_0(p_26, bodies_0[_S760 + u32(2)].xyz * rotate_0(conj_0(p_26), cross(contact_22 - com_7, force_4)));
        var c1_4 : vec4<f32> = chunks_0[_S761 + u32(1)];
        var c2_5 : vec4<f32> = chunks_0[_S761 + u32(2)];
        var _S767 : f32 = alpha_1.x;
        var _S768 : f32 = c1_4.w;
        var _S769 : f32 = alpha_1.y;
        var _S770 : f32 = c2_5.x;
        var _S771 : f32 = alpha_1.z;
        var _S772 : f32 = c2_5.y;
        var t_17 : vec3<f32> = t_16 - vec3<f32>(c1_4.x * _S767 + _S768 * _S769 + _S770 * _S771, _S768 * _S767 + c1_4.y * _S769 + _S772 * _S771, _S770 * _S767 + _S772 * _S769 + c1_4.z * _S771);
        f_14 = f_14 - vec3<f32>(c0_5.w) * (force_4 * vec3<f32>(inv_mass_7) + cross(alpha_1, c0_5.xyz - com_7));
        t_16 = t_17;
    }
    var _S773 : u32 = st_f_0(k_62, u32(14));
    var _S774 : f32;
    if(fixed_2)
    {
        _S774 = 1.0f;
    }
    else
    {
        _S774 = 0.0f;
    }
    lp_0[_S773] = vec4<f32>(f_14, _S774);
    lp_0[_S773 + u32(1)] = vec4<f32>(t_16, 0.0f);
    var c_35 : u32 = u32(0);
    loop
    {
        if(c_35 < u32(2))
        {
        }
        else
        {
            break;
        }
        var _S775 : u32 = st_x_0(k_62, u32(14), c_35);
        var _S776 : vec4<f32> = vec4<f32>(0.0f);
        lp_0[_S775] = _S776;
        lp_0[_S775 + u32(1)] = _S776;
        c_35 = c_35 + u32(1);
    }
    var _S777 : u32 = st_d_0(k_62, u32(14));
    var _S778 : vec4<f32> = vec4<f32>(0.0f);
    lp_0[_S777] = _S778;
    lp_0[_S777 + u32(1)] = _S778;
    return;
}

fn device_group_barrier_0()
{
    storageBarrier(); textureBarrier(); workgroupBarrier();;
    return;
}

fn cs_break_0( i_26 : u32,  s_28 : u32)
{
    var bond_13 : vec4<u32> = bonds_0[i_26];
    var b_86 : LpBond_0 = lp_bond_0(i_26);
    var _S779 : u32 = bond_13.x;
    var _S780 : u32 = bond_13.y;
    var q_lin_12 : vec3<f32>;
    var q_ang_12 : vec3<f32>;
    st_force_2(b_86, _S779, _S780, u32(14), u32(0), &(q_lin_12), &(q_ang_12));
    if((params_0.load_model_0) == u32(1))
    {
        var b_lin_0 : vec3<f32>;
        var b_ang_0 : vec3<f32>;
        lp_force_2(b_86, _S779, _S780, u32(0), &(b_lin_0), &(b_ang_0));
        q_lin_12 = q_lin_12 + b_lin_0;
        q_ang_12 = q_ang_12 + b_ang_0;
    }
    var idx_2 : vec4<f32> = failure_indices_0(lp_material_0(b_86.law_0.ids_3.x), b_86.law_0, stress_measures_0(b_86.law_0, q_lin_12, q_ang_12), b_86.law_0.geom1_0.w);
    if((max(max(idx_2.x, idx_2.y), max(idx_2.z, idx_2.w))) >= 1.0f)
    {
        work_0[w_alive_0() + i_26] = u32(0);
        var _S781 : u32 = atomicOr(&(atom_0[a_dirty_0() + s_28]), u32(1));
        var _S782 : u32 = a_counters_0();
        var _S783 : u32 = atomicAdd(&(atom_0[_S782]), u32(1));
        var _S784 : u32 = atomicAdd(&(atom_0[_S782 + u32(1)]), u32(1));
        event_broken_0(i_26);
        var _S785 : u32 = atomicAdd(&(atom_0[_S782 + u32(17)]), u32(1));
    }
    return;
}

@compute
@workgroup_size(256, 1, 1)
fn fr_cs_solve(@builtin(workgroup_id) group_3 : vec3<u32>, @builtin(local_invocation_id) thread_6 : vec3<u32>)
{
    var _S786 : bool;
    var j3_0 : u32;
    var s_29 : u32 = work_0[w_cs_bodies_0() + group_3.x];
    var t_18 : u32 = thread_6.x;
    var _S787 : u32 = a_cs_0(work_0[w_cs_bodies_0() + group_3.x]);
    var _S788 : u32 = atomicLoad(&(atom_0[_S787 + u32(6)]));
    var _S789 : u32 = atomicLoad(&(atom_0[_S787 + u32(5)]));
    var j_12 : u32 = t_18;
    loop
    {
        if(j_12 < _S789)
        {
        }
        else
        {
            break;
        }
        cs_load_0(work_0[w_cs_list_0() + _S788 + j_12], s_29);
        j_12 = j_12 + u32(256);
    }
    device_group_barrier_0();
    var j2_1 : u32 = t_18;
    loop
    {
        if(j2_1 < _S789)
        {
        }
        else
        {
            break;
        }
        var k_63 : u32 = work_0[w_cs_list_0() + _S788 + j2_1];
        var _S790 : u32 = st_f_0(work_0[w_cs_list_0() + _S788 + j2_1], u32(14));
        if((lp_0[_S790].w) == 0.0f)
        {
            var _S791 : bool = lp_factor_0(k_63);
            _S786 = !_S791;
        }
        else
        {
            _S786 = false;
        }
        if(_S786)
        {
            lp_0[_S790][i32(3)] = 1.0f;
            var _S792 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(64));
        }
        j2_1 = j2_1 + u32(256);
    }
    device_group_barrier_0();
    var sweep_0 : u32 = u32(0);
    loop
    {
        if(sweep_0 < (params_0.cs_sweeps_0))
        {
        }
        else
        {
            break;
        }
        j3_0 = t_18;
        loop
        {
            if(j3_0 < _S789)
            {
            }
            else
            {
                break;
            }
            st_sweep_0(work_0[w_cs_list_0() + _S788 + j3_0], u32(14), sweep_0 % u32(2), params_0.cs_c1_0, params_0.cs_c2_0);
            j3_0 = j3_0 + u32(256);
        }
        device_group_barrier_0();
        sweep_0 = sweep_0 + u32(1);
    }
    j3_0 = t_18;
    loop
    {
        if(j3_0 < _S789)
        {
        }
        else
        {
            break;
        }
        var k_64 : u32 = work_0[w_cs_list_0() + _S788 + j3_0];
        var range_4 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * work_0[w_cs_list_0() + _S788 + j3_0]];
        var _S793 : u32 = (bitcast<u32>((range_4.x)));
        var _S794 : u32 = (bitcast<u32>((range_4.y)));
        var e_8 : u32 = u32(0);
        loop
        {
            if(e_8 < _S794)
            {
            }
            else
            {
                break;
            }
            var i_27 : u32 = adj_bond_0(_S793 + e_8);
            if((bonds_0[i_27].x) == k_64)
            {
                _S786 = work_0[w_alive_0() + i_27] != u32(0);
            }
            else
            {
                _S786 = false;
            }
            if(_S786)
            {
                cs_break_0(i_27, s_29);
            }
            e_8 = e_8 + u32(1);
        }
        j3_0 = j3_0 + u32(256);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_gp_pieces(@builtin(global_invocation_id) id_81 : vec3<u32>)
{
    var k_65 : u32 = id_81.x;
    if(k_65 >= (params_0.chunk_count_0))
    {
        return;
    }
    var mark_0 : u32 = work_0[w_carry_0() + k_65];
    var _S795 : bool;
    if(work_0[w_carry_0() + k_65] != u32(0))
    {
        _S795 = ((mark_0 & (u32(2147483648)))) != u32(0);
    }
    else
    {
        _S795 = false;
    }
    if(_S795)
    {
        atomicStore(&(atom_0[a_il_0(body_of_0(k_65))]), u32(1));
    }
    return;
}

fn gp_plug_chunk_0( k_66 : u32,  mark_1 : u32) -> bool
{
    var b_87 : u32 = body_of_0(k_66);
    var _S796 : bool;
    if(((mark_1 & (u32(2147483648)))) == u32(0))
    {
        var _S797 : u32 = atomicLoad(&(atom_0[a_il_0(b_87)]));
        _S796 = _S797 == u32(0);
    }
    else
    {
        _S796 = false;
    }
    if(_S796)
    {
        _S796 = (bodies_0[u32(7) * b_87].w) > 0.0f;
    }
    else
    {
        _S796 = false;
    }
    return _S796;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_gp_mass(@builtin(global_invocation_id) id_82 : vec3<u32>)
{
    var k_67 : u32 = id_82.x;
    if(k_67 >= (params_0.chunk_count_0))
    {
        return;
    }
    var mark_2 : u32 = work_0[w_carry_0() + k_67];
    if(work_0[w_carry_0() + k_67] == u32(0))
    {
        return;
    }
    var s_30 : u32 = ((mark_2 & (u32(1073741823)))) - u32(1);
    var in_plug_0 : bool = gp_plug_chunk_0(k_67, mark_2);
    if(in_plug_0)
    {
        add64_0(a_il_0(s_30) + u32(2), chunks_0[u32(4) * k_67].w, params_0.scale_m_0);
    }
    var _S798 : u32 = atomicLoad(&(atom_0[a_cs_0(s_30) + u32(1)]));
    var _S799 : bool;
    if(k_67 == (_S798 - u32(1)))
    {
        _S799 = in_plug_0;
    }
    else
    {
        _S799 = false;
    }
    if(_S799)
    {
        var _S800 : u32 = atomicOr(&(atom_0[a_il_0(s_30) + u32(1)]), u32(1));
    }
    if(((mark_2 & (u32(1073741824)))) != u32(0))
    {
        _S799 = !in_plug_0;
    }
    else
    {
        _S799 = false;
    }
    if(_S799)
    {
        var _S801 : u32 = atomicOr(&(atom_0[a_il_0(s_30) + u32(1)]), u32(2));
    }
    return;
}

fn gp_exchange_0( s_31 : u32,  d_28 : ptr<function, vec3<f32>>,  v_wall_2 : ptr<function, vec3<f32>>,  v_r_2 : ptr<function, f32>,  closing_2 : ptr<function, f32>) -> bool
{
    var _S802 : u32 = lp_body_0(s_31);
    (*d_28) = to_rubble_0(lp_0[_S802 + u32(3)].xyz);
    var _S803 : vec3<f32> = lp_0[_S802].xyz;
    (*v_wall_2) = _S803;
    var m_s_0 : f32 = lp_0[_S802 + u32(5)].z;
    var _S804 : u32 = a_il_0(s_31);
    var plug_mass_2 : f32 = read64_0(_S804 + u32(2), params_0.scale_m_0);
    var _S805 : f32 = max(dot(bodies_0[u32(7) * (bitcast<u32>((lp_0[_S802 + u32(4)].w))) + u32(3)].xyz - _S803, (*d_28)), 0.0f);
    (*closing_2) = _S805;
    (*v_r_2) = m_s_0 * _S805 / (m_s_0 + plug_mass_2);
    var _S806 : u32 = atomicLoad(&(atom_0[_S804 + u32(1)]));
    var _S807 : bool;
    if(_S806 == u32(1))
    {
        _S807 = plug_mass_2 > 0.0f;
    }
    else
    {
        _S807 = false;
    }
    return _S807;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_gp_carry(@builtin(global_invocation_id) id_83 : vec3<u32>)
{
    var k_68 : u32 = id_83.x;
    if(k_68 >= (params_0.chunk_count_0))
    {
        return;
    }
    var mark_3 : u32 = work_0[w_carry_0() + k_68];
    var _S808 : bool;
    if(work_0[w_carry_0() + k_68] == u32(0))
    {
        _S808 = true;
    }
    else
    {
        var _S809 : bool = gp_plug_chunk_0(k_68, mark_3);
        _S808 = !_S809;
    }
    if(_S808)
    {
        return;
    }
    var d_29 : vec3<f32>;
    var v_wall_3 : vec3<f32>;
    var v_r_3 : f32;
    var closing_3 : f32;
    var _S810 : bool = gp_exchange_0(((mark_3 & (u32(1073741823)))) - u32(1), &(d_29), &(v_wall_3), &(v_r_3), &(closing_3));
    if(!_S810)
    {
        return;
    }
    var _S811 : u32 = body_of_0(k_68);
    var region_6 : u32 = u32(0);
    loop
    {
        if(region_6 < u32(2))
        {
        }
        else
        {
            break;
        }
        var _S812 : vec3<f32> = v_wall_3 + d_29 * vec3<f32>(v_r_3);
        bodies_0[u32(7) * (_S811 + region_6 * params_0.max_bodies_0) + u32(3)].x = _S812.x;
        bodies_0[u32(7) * (_S811 + region_6 * params_0.max_bodies_0) + u32(3)].y = _S812.y;
        bodies_0[u32(7) * (_S811 + region_6 * params_0.max_bodies_0) + u32(3)].z = _S812.z;
        region_6 = region_6 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_gp_striker(@builtin(global_invocation_id) id_84 : vec3<u32>)
{
    var _S813 : u32 = id_84.x;
    var _S814 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(18)]));
    if(_S813 >= _S814)
    {
        return;
    }
    var s_32 : u32 = work_0[w_cs_bodies_0() + _S813];
    var d_30 : vec3<f32>;
    var v_wall_4 : vec3<f32>;
    var v_r_4 : f32;
    var closing_4 : f32;
    var _S815 : bool = gp_exchange_0(work_0[w_cs_bodies_0() + _S813], &(d_30), &(v_wall_4), &(v_r_4), &(closing_4));
    if(!_S815)
    {
        return;
    }
    var _S816 : u32 = lp_body_0(s_32);
    var sb_3 : u32 = (bitcast<u32>((lp_0[_S816 + u32(4)].w)));
    var _S817 : u32 = u32(7) * sb_3;
    var _S818 : vec3<f32> = bodies_0[_S817 + u32(3)].xyz + d_30 * vec3<f32>((v_r_4 - closing_4));
    var _S819 : vec3<f32> = bodies_0[_S817].xyz + d_30 * vec3<f32>(((closing_4 - v_r_4) * clamp(lp_0[_S816 + u32(5)].w, 0.0f, params_0.dt_0)));
    var region_7 : u32 = u32(0);
    loop
    {
        if(region_7 < u32(2))
        {
        }
        else
        {
            break;
        }
        var at_29 : u32 = u32(7) * (sb_3 + region_7 * params_0.max_bodies_0);
        bodies_0[at_29].x = _S819.x;
        bodies_0[at_29].y = _S819.y;
        bodies_0[at_29].z = _S819.z;
        bodies_0[at_29 + u32(3)].x = _S818.x;
        bodies_0[at_29 + u32(3)].y = _S818.y;
        bodies_0[at_29 + u32(3)].z = _S818.z;
        region_7 = region_7 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_gp_clean(@builtin(global_invocation_id) id_85 : vec3<u32>)
{
    var k_69 : u32 = id_85.x;
    if(k_69 >= (params_0.chunk_count_0))
    {
        return;
    }
    var _S820 : u32 = w_carry_0() + k_69;
    var mark_4 : u32 = work_0[_S820];
    if(work_0[_S820] == u32(0))
    {
        return;
    }
    work_0[_S820] = u32(0);
    atomicStore(&(atom_0[a_il_0(body_of_0(k_69))]), u32(0));
    var s_33 : u32 = ((mark_4 & (u32(1073741823)))) - u32(1);
    var w_10 : u32 = u32(1);
    loop
    {
        if(w_10 < u32(6))
        {
        }
        else
        {
            break;
        }
        atomicStore(&(atom_0[a_il_0(s_33) + w_10]), u32(0));
        w_10 = w_10 + u32(1);
    }
    lp_0[lp_body_0(s_33)] = vec4<f32>(0.0f);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_gi_begin(@builtin(global_invocation_id) id_86 : vec3<u32>)
{
    var _S821 : u32 = a_counters_0();
    atomicStore(&(atom_0[_S821 + u32(18)]), u32(0));
    atomicStore(&(atom_0[_S821 + u32(19)]), u32(0));
    return;
}

var<workgroup> g_gi_x_0 : array<f32, i32(256)>;

var<workgroup> g_gi_m_0 : array<f32, i32(256)>;

fn gi_acc_0( lo_6 : ptr<function, u32>,  hi_6 : ptr<function, u32>,  value_4 : f32)
{
    var x_10 : f32 = round(value_4 * 1.073741824e+09f);
    var x_11 : f32;
    if(!((abs(x_10)) < 3.99999993722699776e+18f))
    {
        x_11 = 0.0f;
    }
    else
    {
        x_11 = x_10;
    }
    var u_13 : f32 = abs(x_11);
    var h_7 : f32 = floor(u_13 * 2.32830643653869629e-10f);
    var l_4 : u32 = u32(u_13 - h_7 * 4.294967296e+09f);
    var g_0 : u32 = u32(h_7);
    var l_5 : u32;
    var g_1 : u32;
    if(x_11 < 0.0f)
    {
        var l_6 : u32 = ~l_4 + u32(1);
        var _S822 : u32 = ~g_0;
        if(l_6 == u32(0))
        {
            l_5 = u32(1);
        }
        else
        {
            l_5 = u32(0);
        }
        var _S823 : u32 = _S822 + l_5;
        l_5 = l_6;
        g_1 = _S823;
    }
    else
    {
        l_5 = l_4;
        g_1 = g_0;
    }
    var sum_4 : u32 = (*lo_6) + l_5;
    if(sum_4 < (*lo_6))
    {
        l_5 = u32(1);
    }
    else
    {
        l_5 = u32(0);
    }
    (*hi_6) = (*hi_6) + (g_1 + l_5);
    (*lo_6) = sum_4;
    return;
}

var<workgroup> g_gi_lo_0 : array<u32, i32(1280)>;

var<workgroup> g_gi_hi_0 : array<u32, i32(1280)>;

fn gi_value_0( lo_7 : u32,  hi_7 : u32) -> f32
{
    var negative_0 : bool = ((hi_7 & (u32(2147483648)))) != u32(0);
    var _S824 : u32;
    var _S825 : u32;
    if(negative_0)
    {
        var _S826 : u32 = ~lo_7 + u32(1);
        var _S827 : u32 = ~hi_7;
        if(_S826 == u32(0))
        {
            _S824 = u32(1);
        }
        else
        {
            _S824 = u32(0);
        }
        _S824 = _S827 + _S824;
        _S825 = _S826;
    }
    else
    {
        _S824 = hi_7;
        _S825 = lo_7;
    }
    var v_19 : f32 = (f32(_S824) * 4.294967296e+09f + f32(_S825)) / 1.073741824e+09f;
    var _S828 : f32;
    if(negative_0)
    {
        _S828 = - v_19;
    }
    else
    {
        _S828 = v_19;
    }
    return _S828;
}

fn gi_dlf_0( r_31 : f32) -> f32
{
    if(!(r_31 > 0.0f))
    {
        return 0.0f;
    }
    if(r_31 > 33.0f)
    {
        return r_31 / (r_31 - 1.0f);
    }
    if((abs(r_31 - 1.0f)) < 0.00009999999747379f)
    {
        return 1.57079637050628662f;
    }
    var _S829 : f32 = r_31 * r_31;
    var _S830 : f32 = r_31 + 1.0f;
    var _S831 : u32 = u32(floor(0.5f * _S830));
    var best_2 : f32 = abs(2.0f * r_31 * cos(1.57079637050628662f * r_31) / (1.0f - _S829));
    var l_7 : u32 = u32(1);
    loop
    {
        if(l_7 <= _S831)
        {
        }
        else
        {
            break;
        }
        var a_15 : f32 = 6.28318548202514648f * f32(l_7) / _S830;
        var _S832 : f32 = max(best_2, abs((sin(a_15) - sin(r_31 * a_15) / r_31) / (1.0f - 1.0f / _S829)));
        var _S833 : u32 = l_7 + u32(1);
        best_2 = _S832;
        l_7 = _S833;
    }
    return best_2;
}

fn gi_factor_0( s_34 : u32,  t_19 : u32,  base_3 : u32,  count_2 : u32) -> f32
{
    var _S834 : bool;
    var x2_0 : f32 = 0.0f;
    var mm_0 : f32 = 0.0f;
    var j_13 : u32 = t_19;
    loop
    {
        if(j_13 < count_2)
        {
        }
        else
        {
            break;
        }
        var u_14 : vec3<f32> = lp_0[st_x_0(work_0[w_cs_list_0() + base_3 + j_13], u32(14), u32(0))].xyz;
        var _S835 : f32 = max(x2_0, dot(u_14, u_14));
        var _S836 : f32 = max(mm_0, chunks_0[u32(4) * work_0[w_cs_list_0() + base_3 + j_13]].w);
        var j_14 : u32 = j_13 + u32(256);
        x2_0 = _S835;
        mm_0 = _S836;
        j_13 = j_14;
    }
    g_gi_x_0[t_19] = x2_0;
    g_gi_m_0[t_19] = mm_0;
    workgroupBarrier();
    var step_6 : u32 = u32(128);
    loop
    {
        if(step_6 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(t_19 < step_6)
        {
            var _S837 : u32 = t_19 + step_6;
            g_gi_x_0[t_19] = max(g_gi_x_0[t_19], g_gi_x_0[_S837]);
            g_gi_m_0[t_19] = max(g_gi_m_0[t_19], g_gi_m_0[_S837]);
        }
        workgroupBarrier();
        step_6 = (step_6 >> (u32(1)));
    }
    var x2_1 : f32 = g_gi_x_0[i32(0)];
    var mm_1 : f32 = g_gi_m_0[i32(0)];
    var xn_0 : f32 = sqrt(g_gi_x_0[i32(0)]);
    var _S838 : u32 = lp_body_0(s_34);
    var f0_0 : f32 = lp_0[_S838 + u32(2)].w;
    var any_1 : bool;
    if((g_gi_x_0[i32(0)]) > 0.0f)
    {
        any_1 = mm_1 > 0.0f;
    }
    else
    {
        any_1 = false;
    }
    if(any_1)
    {
        any_1 = f0_0 > 0.0f;
    }
    else
    {
        any_1 = false;
    }
    var lo_8 : array<u32, i32(5)>;
    var hi_8 : array<u32, i32(5)>;
    var i_28 : u32 = u32(0);
    loop
    {
        if(i_28 < u32(5))
        {
        }
        else
        {
            break;
        }
        lo_8[i_28] = u32(0);
        hi_8[i_28] = u32(0);
        i_28 = i_28 + u32(1);
    }
    var j2_2 : u32 = t_19;
    loop
    {
        if(any_1)
        {
            _S834 = j2_2 < count_2;
        }
        else
        {
            _S834 = false;
        }
        if(_S834)
        {
        }
        else
        {
            break;
        }
        var _S839 : u32 = st_x_0(work_0[w_cs_list_0() + base_3 + j2_2], u32(14), u32(0));
        var u_15 : vec3<f32> = lp_0[_S839].xyz;
        var th_0 : vec3<f32> = lp_0[_S839 + u32(1)].xyz;
        var _S840 : u32 = st_f_0(work_0[w_cs_list_0() + base_3 + j2_2], u32(14));
        var _S841 : u32 = u32(4) * work_0[w_cs_list_0() + base_3 + j2_2];
        var c0_6 : vec4<f32> = chunks_0[_S841];
        var c1_5 : vec4<f32> = chunks_0[_S841 + u32(1)];
        var c2_6 : vec4<f32> = chunks_0[_S841 + u32(2)];
        var _S842 : f32 = th_0.x;
        var _S843 : f32 = c1_5.w;
        var _S844 : f32 = th_0.y;
        var _S845 : f32 = c2_6.x;
        var _S846 : f32 = th_0.z;
        var _S847 : f32 = c2_6.y;
        var ith_0 : vec3<f32> = vec3<f32>(c1_5.x * _S842 + _S843 * _S844 + _S845 * _S846, _S843 * _S842 + c1_5.y * _S844 + _S847 * _S846, _S845 * _S842 + _S847 * _S844 + c1_5.z * _S846);
        var _S848 : f32 = (dot(lp_0[_S840].xyz, u_15) + dot(lp_0[_S840 + u32(1)].xyz, th_0)) / (f0_0 * xn_0);
        var _S849 : u32 = lo_8[i32(0)];
        var _S850 : u32 = hi_8[i32(0)];
        gi_acc_0(&(_S849), &(_S850), _S848);
        lo_8[i32(0)] = _S849;
        hi_8[i32(0)] = _S850;
        var _S851 : f32 = c0_6.w;
        var _S852 : f32 = (_S851 * dot(u_15, u_15) + dot(th_0, ith_0)) / (mm_1 * x2_1);
        var _S853 : u32 = lo_8[i32(1)];
        var _S854 : u32 = hi_8[i32(1)];
        gi_acc_0(&(_S853), &(_S854), _S852);
        lo_8[i32(1)] = _S853;
        hi_8[i32(1)] = _S854;
        var p_27 : vec3<f32> = u_15 * vec3<f32>((_S851 / (mm_1 * xn_0)));
        var _S855 : f32 = p_27.x;
        var _S856 : u32 = lo_8[i32(2)];
        var _S857 : u32 = hi_8[i32(2)];
        gi_acc_0(&(_S856), &(_S857), _S855);
        lo_8[i32(2)] = _S856;
        hi_8[i32(2)] = _S857;
        var _S858 : f32 = p_27.y;
        var _S859 : u32 = lo_8[i32(3)];
        var _S860 : u32 = hi_8[i32(3)];
        gi_acc_0(&(_S859), &(_S860), _S858);
        lo_8[i32(3)] = _S859;
        hi_8[i32(3)] = _S860;
        var _S861 : f32 = p_27.z;
        var _S862 : u32 = lo_8[i32(4)];
        var _S863 : u32 = hi_8[i32(4)];
        gi_acc_0(&(_S862), &(_S863), _S861);
        lo_8[i32(4)] = _S862;
        hi_8[i32(4)] = _S863;
        j2_2 = j2_2 + u32(256);
    }
    var i2_2 : u32 = u32(0);
    loop
    {
        if(i2_2 < u32(5))
        {
        }
        else
        {
            break;
        }
        var _S864 : u32 = u32(5) * t_19 + i2_2;
        g_gi_lo_0[_S864] = lo_8[i2_2];
        g_gi_hi_0[_S864] = hi_8[i2_2];
        i2_2 = i2_2 + u32(1);
    }
    workgroupBarrier();
    var step2_0 : u32 = u32(128);
    loop
    {
        if(step2_0 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(t_19 < step2_0)
        {
            var i3_1 : u32 = u32(0);
            loop
            {
                if(i3_1 < u32(5))
                {
                }
                else
                {
                    break;
                }
                var a_16 : u32 = u32(5) * t_19 + i3_1;
                var o_11 : u32 = u32(5) * (t_19 + step2_0) + i3_1;
                var sum_5 : u32 = g_gi_lo_0[a_16] + g_gi_lo_0[o_11];
                var _S865 : u32 = g_gi_hi_0[o_11];
                if(sum_5 < (g_gi_lo_0[a_16]))
                {
                    j_13 = u32(1);
                }
                else
                {
                    j_13 = u32(0);
                }
                g_gi_hi_0[a_16] = g_gi_hi_0[a_16] + (_S865 + j_13);
                g_gi_lo_0[a_16] = sum_5;
                i3_1 = i3_1 + u32(1);
            }
        }
        workgroupBarrier();
        step2_0 = (step2_0 >> (u32(1)));
    }
    var work_sum_0 : f32 = gi_value_0(g_gi_lo_0[i32(0)], g_gi_hi_0[i32(0)]);
    var inertia_0 : f32 = gi_value_0(g_gi_lo_0[i32(1)], g_gi_hi_0[i32(1)]);
    var p_sum_0 : vec3<f32> = vec3<f32>(gi_value_0(g_gi_lo_0[i32(2)], g_gi_hi_0[i32(2)]), gi_value_0(g_gi_lo_0[i32(3)], g_gi_hi_0[i32(3)]), gi_value_0(g_gi_lo_0[i32(4)], g_gi_hi_0[i32(4)]));
    var inv_mass_8 : f32 = bodies_0[u32(7) * s_34].w;
    var _S866 : u32 = atomicLoad(&(atom_0[a_cs_0(s_34) + u32(4)]));
    if(_S866 == u32(0))
    {
        _S834 = inv_mass_8 > 0.0f;
    }
    else
    {
        _S834 = false;
    }
    var inertia_1 : f32;
    if(_S834)
    {
        inertia_1 = inertia_0 - mm_1 * inv_mass_8 * dot(p_sum_0, p_sum_0);
    }
    else
    {
        inertia_1 = inertia_0;
    }
    var w_11 : f32 = f0_0 * xn_0 * work_sum_0;
    var m_6 : f32 = mm_1 * x2_1 * inertia_1;
    if(any_1)
    {
        any_1 = w_11 > 0.0f;
    }
    else
    {
        any_1 = false;
    }
    if(any_1)
    {
        any_1 = m_6 > 0.0f;
    }
    else
    {
        any_1 = false;
    }
    var omega_0 : f32;
    if(any_1)
    {
        omega_0 = sqrt(w_11 / m_6);
    }
    else
    {
        omega_0 = 0.0f;
    }
    var _S867 : u32 = _S838 + u32(6);
    var tau_4 : f32 = lp_0[_S867].z;
    if(t_19 == u32(0))
    {
        any_1 = count_2 > u32(0);
    }
    else
    {
        any_1 = false;
    }
    if(any_1)
    {
        lp_0[_S867][i32(3)] = omega_0;
    }
    if(omega_0 > 0.0f)
    {
        any_1 = tau_4 > 0.0f;
    }
    else
    {
        any_1 = false;
    }
    if(any_1)
    {
        x2_0 = gi_dlf_0(omega_0 * tau_4 / 3.14159274101257324f);
    }
    else
    {
        x2_0 = 1.0f;
    }
    return x2_0;
}

fn gi_depth_0( k_70 : u32,  contact_23 : vec3<f32>,  u_16 : vec3<f32>) -> f32
{
    var _S868 : f32 = max(dot(chunks_0[u32(4) * k_70].xyz - contact_23, u_16), 0.0f);
    var at_30 : u32 = k_70;
    var hop_0 : u32 = u32(0);
    loop
    {
        if(hop_0 < u32(64))
        {
        }
        else
        {
            break;
        }
        var _S869 : u32 = u32(4) * at_30;
        var _S870 : vec3<f32> = chunks_0[_S869].xyz;
        var range_5 : vec4<f32> = ext_0[params_0.ext_chunks_0 + _S869];
        var _S871 : u32 = (bitcast<u32>((range_5.x)));
        var _S872 : u32 = (bitcast<u32>((range_5.y)));
        var best_3 : f32 = 0.0f;
        var next_2 : u32 = u32(4294967295);
        var e_9 : u32 = u32(0);
        loop
        {
            if(e_9 < _S872)
            {
            }
            else
            {
                break;
            }
            var i_29 : u32 = adj_bond_0(_S871 + e_9);
            if(work_0[w_alive_0() + i_29] == u32(0))
            {
                e_9 = e_9 + u32(1);
                continue;
            }
            var bond_14 : vec4<u32> = bonds_0[i_29];
            var _S873 : u32 = bond_14.x;
            var o_12 : u32;
            if(_S873 == at_30)
            {
                o_12 = bond_14.y;
            }
            else
            {
                o_12 = _S873;
            }
            var d_31 : vec3<f32> = chunks_0[u32(4) * o_12].xyz - _S870;
            var along_2 : f32 = dot(d_31, u_16);
            var _S874 : bool;
            if(along_2 > 0.0f)
            {
                _S874 = (along_2 * along_2) >= (0.25f * dot(d_31, d_31));
            }
            else
            {
                _S874 = false;
            }
            var _S875 : bool;
            if(_S874)
            {
                _S875 = along_2 > best_3;
            }
            else
            {
                _S875 = false;
            }
            var next_3 : u32;
            var best_4 : f32;
            if(_S875)
            {
                best_4 = along_2;
                next_3 = o_12;
            }
            else
            {
                best_4 = best_3;
                next_3 = next_2;
            }
            best_3 = best_4;
            next_2 = next_3;
            e_9 = e_9 + u32(1);
        }
        if(next_2 == u32(4294967295))
        {
            return dot(chunks_0[_S869].xyz - contact_23, u_16) + _S868;
        }
        var _S876 : u32 = hop_0 + u32(1);
        at_30 = next_2;
        hop_0 = _S876;
    }
    var _S877 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(512));
    return 0.0f;
}

fn gp_in_cylinder_0( p_28 : vec3<f32>,  contact_24 : vec3<f32>,  axis_4 : vec3<f32>,  depth_3 : f32,  radius_1 : f32) -> bool
{
    var d_32 : vec3<f32> = p_28 - contact_24;
    var along_3 : f32 = dot(d_32, axis_4);
    var _S878 : bool;
    if(along_3 >= -9.99999997475242708e-07f)
    {
        _S878 = along_3 <= (depth_3 + 9.99999997475242708e-07f);
    }
    else
    {
        _S878 = false;
    }
    if(_S878)
    {
        _S878 = (length(d_32 - axis_4 * vec3<f32>(along_3))) <= (radius_1 + 9.99999997475242708e-07f);
    }
    else
    {
        _S878 = false;
    }
    return _S878;
}

fn gi_energy_breaks_0( mat_2 : JointMaterial_0,  law_1 : JointBond_0,  idx_3 : vec4<f32>,  q_lin_13 : vec3<f32>,  q_ang_13 : vec3<f32>) -> bool
{
    var kn_0 : f32 = law_1.stiff0_0.x;
    var ks_0 : f32 = law_1.stiff0_0.y;
    var psi_c_0 : f32;
    if(ks_0 > 0.0f)
    {
        var _S879 : f32 = q_lin_13.x;
        var _S880 : f32 = q_lin_13.y;
        psi_c_0 = (_S879 * _S879 + _S880 * _S880) / ks_0;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    var _S881 : f32 = law_1.stiff0_0.z;
    var l_ts_0 : f32;
    if(_S881 > 0.0f)
    {
        var _S882 : f32 = q_ang_13.x;
        l_ts_0 = _S882 * _S882 / _S881;
    }
    else
    {
        l_ts_0 = 0.0f;
    }
    var _S883 : f32 = psi_c_0 + l_ts_0;
    var _S884 : f32 = law_1.stiff0_0.w;
    if(_S884 > 0.0f)
    {
        var _S885 : f32 = q_ang_13.y;
        psi_c_0 = _S885 * _S885 / _S884;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    var _S886 : f32 = _S883 + psi_c_0;
    var _S887 : f32 = law_1.stiff1_0.x;
    if(_S887 > 0.0f)
    {
        var _S888 : f32 = q_ang_13.z;
        psi_c_0 = _S888 * _S888 / _S887;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    var _S889 : f32 = _S886 + psi_c_0;
    var _S890 : f32 = q_lin_13.z;
    var _S891 : bool;
    if(_S890 > 0.0f)
    {
        _S891 = kn_0 > 0.0f;
    }
    else
    {
        _S891 = false;
    }
    if(_S891)
    {
        psi_c_0 = _S890 * _S890 / kn_0;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    var psi_ts_0 : f32 = 0.5f * (_S889 + psi_c_0);
    if(_S890 < 0.0f)
    {
        _S891 = kn_0 > 0.0f;
    }
    else
    {
        _S891 = false;
    }
    if(_S891)
    {
        psi_c_0 = 0.5f * _S890 * _S890 / kn_0;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    var _S892 : f32 = idx_3.x;
    var _S893 : f32 = idx_3.y;
    var tension_1 : bool = _S892 >= _S893;
    if(tension_1)
    {
        l_ts_0 = _S892;
    }
    else
    {
        l_ts_0 = _S893;
    }
    var g_ts_0 : f32;
    if(tension_1)
    {
        g_ts_0 = mat_2.energy_0.y;
    }
    else
    {
        g_ts_0 = mat_2.energy_0.z;
    }
    var _S894 : f32 = max(idx_3.z, idx_3.w);
    var a_17 : f32 = law_1.geom0_0.x;
    if(l_ts_0 > 1.0f)
    {
        _S891 = psi_ts_0 >= (g_ts_0 * a_17 * l_ts_0);
    }
    else
    {
        _S891 = false;
    }
    if(_S891)
    {
        _S891 = true;
    }
    else
    {
        if(_S894 > 1.0f)
        {
            _S891 = psi_c_0 > 0.0f;
        }
        else
        {
            _S891 = false;
        }
        if(_S891)
        {
            _S891 = psi_c_0 >= (mat_2.energy_0.w * a_17 * _S894);
        }
        else
        {
            _S891 = false;
        }
    }
    return _S891;
}

fn gp_fracture_energy_0( mat_3 : JointMaterial_0,  law_2 : JointBond_0,  idx_4 : vec4<f32>,  q_lin_14 : vec3<f32>,  q_ang_14 : vec3<f32>,  energy_rule_0 : bool) -> f32
{
    var _S895 : f32 = idx_4.x;
    var _S896 : f32 = idx_4.y;
    var tension_2 : bool = _S895 >= _S896;
    var l_ts_1 : f32;
    if(tension_2)
    {
        l_ts_1 = _S895;
    }
    else
    {
        l_ts_1 = _S896;
    }
    var g_ts_1 : f32;
    if(tension_2)
    {
        g_ts_1 = mat_3.energy_0.y;
    }
    else
    {
        g_ts_1 = mat_3.energy_0.z;
    }
    var _S897 : f32 = max(idx_4.z, idx_4.w);
    var a_18 : f32 = law_2.geom0_0.x;
    var _S898 : bool = _S897 > l_ts_1;
    var crushing_0 : bool;
    if(energy_rule_0)
    {
        var kn_1 : f32 = law_2.stiff0_0.x;
        var ks_1 : f32 = law_2.stiff0_0.y;
        var psi_c_1 : f32;
        if(ks_1 > 0.0f)
        {
            var _S899 : f32 = q_lin_14.x;
            var _S900 : f32 = q_lin_14.y;
            psi_c_1 = (_S899 * _S899 + _S900 * _S900) / ks_1;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        var _S901 : f32 = law_2.stiff0_0.z;
        var r_ts_0 : f32;
        if(_S901 > 0.0f)
        {
            var _S902 : f32 = q_ang_14.x;
            r_ts_0 = _S902 * _S902 / _S901;
        }
        else
        {
            r_ts_0 = 0.0f;
        }
        var _S903 : f32 = psi_c_1 + r_ts_0;
        var _S904 : f32 = law_2.stiff0_0.w;
        if(_S904 > 0.0f)
        {
            var _S905 : f32 = q_ang_14.y;
            psi_c_1 = _S905 * _S905 / _S904;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        var _S906 : f32 = _S903 + psi_c_1;
        var _S907 : f32 = law_2.stiff1_0.x;
        if(_S907 > 0.0f)
        {
            var _S908 : f32 = q_ang_14.z;
            psi_c_1 = _S908 * _S908 / _S907;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        var _S909 : f32 = _S906 + psi_c_1;
        var _S910 : f32 = q_lin_14.z;
        if(_S910 > 0.0f)
        {
            crushing_0 = kn_1 > 0.0f;
        }
        else
        {
            crushing_0 = false;
        }
        if(crushing_0)
        {
            psi_c_1 = _S910 * _S910 / kn_1;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        var psi_ts_1 : f32 = 0.5f * (_S909 + psi_c_1);
        if(_S910 < 0.0f)
        {
            crushing_0 = kn_1 > 0.0f;
        }
        else
        {
            crushing_0 = false;
        }
        if(crushing_0)
        {
            psi_c_1 = 0.5f * _S910 * _S910 / kn_1;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        if(l_ts_1 > 1.0f)
        {
            crushing_0 = g_ts_1 > 0.0f;
        }
        else
        {
            crushing_0 = false;
        }
        if(crushing_0)
        {
            r_ts_0 = psi_ts_1 / (g_ts_1 * a_18 * l_ts_1);
        }
        else
        {
            r_ts_0 = 0.0f;
        }
        if(_S897 > 1.0f)
        {
            crushing_0 = (mat_3.energy_0.w) > 0.0f;
        }
        else
        {
            crushing_0 = false;
        }
        var r_c_0 : f32;
        if(crushing_0)
        {
            r_c_0 = psi_c_1 / (mat_3.energy_0.w * a_18 * _S897);
        }
        else
        {
            r_c_0 = 0.0f;
        }
        crushing_0 = r_c_0 > r_ts_0;
    }
    else
    {
        crushing_0 = _S898;
    }
    if(crushing_0)
    {
        l_ts_1 = mat_3.energy_0.w;
    }
    else
    {
        l_ts_1 = g_ts_1;
    }
    return l_ts_1 * a_18;
}

fn gp_verdict_break_0( i_30 : u32,  s_35 : u32,  scale_4 : f32,  contact_25 : vec3<f32>,  axis_5 : vec3<f32>,  depth_4 : f32,  radius_2 : f32,  local_1 : f32)
{
    var bond_15 : vec4<u32> = bonds_0[i_30];
    var b_88 : LpBond_0 = lp_bond_0(i_30);
    var r_32 : f32 = length(b_88.centroid_0 - contact_25);
    if(r_32 <= local_1)
    {
        return;
    }
    var near_0 : bool;
    if(r_32 <= depth_4)
    {
        near_0 = true;
    }
    else
    {
        near_0 = gp_in_cylinder_0(b_88.centroid_0, contact_25, axis_5, depth_4, radius_2);
    }
    var f_15 : f32;
    if(near_0)
    {
        f_15 = params_0.gi_scale_0;
    }
    else
    {
        f_15 = scale_4;
    }
    var _S911 : u32 = bond_15.x;
    var _S912 : u32 = bond_15.y;
    var q_lin_15 : vec3<f32>;
    var q_ang_15 : vec3<f32>;
    st_force_0(b_88, _S911, _S912, u32(14), u32(0), &(q_lin_15), &(q_ang_15));
    q_lin_15 = q_lin_15 * vec3<f32>(f_15);
    q_ang_15 = q_ang_15 * vec3<f32>(f_15);
    if((params_0.load_model_0) == u32(1))
    {
        var b_lin_1 : vec3<f32>;
        var b_ang_1 : vec3<f32>;
        lp_force_0(b_88, _S911, _S912, u32(0), &(b_lin_1), &(b_ang_1));
        q_lin_15 = q_lin_15 + b_lin_1;
        q_ang_15 = q_ang_15 + b_ang_1;
    }
    var mat_4 : JointMaterial_0 = lp_material_0(b_88.law_0.ids_3.x);
    var idx_5 : vec4<f32> = failure_indices_0(mat_4, b_88.law_0, stress_measures_0(b_88.law_0, q_lin_15, q_ang_15), b_88.law_0.geom1_0.w);
    var broken_0 : bool;
    if(near_0)
    {
        broken_0 = (max(max(idx_5.x, idx_5.y), max(idx_5.z, idx_5.w))) >= 1.0f;
    }
    else
    {
        broken_0 = gi_energy_breaks_0(mat_4, b_88.law_0, idx_5, q_lin_15, q_ang_15);
    }
    if(broken_0)
    {
        work_0[w_alive_0() + i_30] = u32(0);
        var _S913 : u32 = atomicOr(&(atom_0[a_dirty_0() + s_35]), u32(1));
        var _S914 : u32 = a_counters_0();
        var _S915 : u32 = atomicAdd(&(atom_0[_S914]), u32(1));
        var _S916 : u32 = atomicAdd(&(atom_0[_S914 + u32(1)]), u32(1));
        event_broken_0(i_30);
        var _S917 : u32 = atomicAdd(&(atom_0[_S914 + u32(17)]), u32(1));
        if((params_0.gi_mode_0) == u32(7))
        {
            broken_0 = radius_2 >= 0.0f;
        }
        else
        {
            broken_0 = false;
        }
        if(broken_0)
        {
            add64_0(a_il_0(s_35) + u32(4), gp_fracture_energy_0(mat_4, b_88.law_0, idx_5, q_lin_15, q_ang_15, !near_0), 1024.0f);
        }
    }
    return;
}

fn gp_verdict_0( s_36 : u32,  t_20 : u32,  base_4 : u32,  count_3 : u32)
{
    var _S918 : f32 = params_0.gi_scale_0;
    var _S919 : f32 = gi_factor_0(s_36, t_20, base_4, count_3);
    var _S920 : f32 = _S918 * _S919;
    device_group_barrier_0();
    var _S921 : u32 = u32(7) * s_36;
    var sq_0 : Quat_0;
    var s_origin_0 : vec3<f32>;
    structure_pose_0(s_36, _S921, &(sq_0), &(s_origin_0));
    var _S922 : u32 = lp_body_0(s_36);
    var r3_0 : vec4<f32> = lp_0[_S922 + u32(3)];
    var r4_0 : vec4<f32> = lp_0[_S922 + u32(4)];
    var r5_0 : vec4<f32> = lp_0[_S922 + u32(5)];
    var _S923 : vec3<f32> = lp_0[_S922 + u32(2)].xyz;
    var contact_26 : vec3<f32> = rotate_0(conj_0(sq_0), _S923 - s_origin_0);
    var _S924 : vec3<f32> = lp_0[_S922 + u32(3)].xyz;
    var axis_6 : vec3<f32> = rotate_0(conj_0(sq_0), _S924);
    var _S925 : u32 = a_cs_0(s_36);
    var _S926 : u32 = atomicLoad(&(atom_0[_S925 + u32(1)]));
    var entry_10 : u32 = _S926 - u32(1);
    var _S927 : u32 = atomicLoad(&(atom_0[_S925 + u32(11)]));
    var instep_0 : bool = _S927 != u32(0);
    var local_2 : f32;
    if(instep_0)
    {
        local_2 = 0.0f;
    }
    else
    {
        local_2 = r4_0.x;
    }
    var _S928 : bool;
    if(instep_0)
    {
        _S928 = count_3 > u32(0);
    }
    else
    {
        _S928 = false;
    }
    var depth_5 : f32;
    if(_S928)
    {
        var _S929 : f32 = gi_depth_0(entry_10, contact_26, axis_6);
        depth_5 = _S929;
    }
    else
    {
        depth_5 = local_2;
    }
    var _S930 : f32 = max(r4_0.y, 0.00100000004749745f);
    var _S931 : f32 = max(r3_0.w, 0.00100000004749745f);
    var radius_3 : f32;
    if(instep_0)
    {
        radius_3 = depth_5 + sqrt(_S930 * pow(15.0f * r4_0.x * _S931 * _S931 / (16.0f * (1.0f / (1.0f / max(r4_0.z, 1.0f) + 1.0f / geometry_0[u32(3) * entry_10 + u32(1)].w)) * sqrt(_S930)), 0.40000000596046448f));
    }
    else
    {
        radius_3 = -1.0f;
    }
    if((params_0.gi_mode_0) == u32(7))
    {
        _S928 = instep_0;
    }
    else
    {
        _S928 = false;
    }
    var j_15 : u32;
    if(_S928)
    {
        j_15 = u32(1);
    }
    else
    {
        j_15 = u32(0);
    }
    var _S932 : u32 = group_uniform_0(j_15, t_20);
    var plug_4 : bool = _S932 != u32(0);
    device_group_barrier_0();
    j_15 = t_20;
    loop
    {
        if(j_15 < count_3)
        {
        }
        else
        {
            break;
        }
        var k_71 : u32 = work_0[w_cs_list_0() + base_4 + j_15];
        var e_10 : u32;
        if(plug_4)
        {
            var _S933 : u32 = s_36 + u32(1);
            if(gp_in_cylinder_0(chunks_0[u32(4) * k_71].xyz, contact_26, axis_6, depth_5, radius_3))
            {
                e_10 = u32(0);
            }
            else
            {
                e_10 = u32(2147483648);
            }
            var mark_5 : u32 = (_S933 | (e_10));
            if(k_71 == entry_10)
            {
                _S928 = true;
            }
            else
            {
                _S928 = il_crossed_0(k_71, _S923 - _S924 * vec3<f32>(_S930), _S924, depth_5 + 2.0f * _S930, _S930);
            }
            var mark_6 : u32;
            if(_S928)
            {
                mark_6 = (mark_5 | (u32(1073741824)));
            }
            else
            {
                mark_6 = mark_5;
            }
            work_0[w_carry_0() + k_71] = mark_6;
        }
        var range_6 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * k_71];
        var _S934 : u32 = (bitcast<u32>((range_6.x)));
        var _S935 : u32 = (bitcast<u32>((range_6.y)));
        e_10 = u32(0);
        loop
        {
            if(e_10 < _S935)
            {
            }
            else
            {
                break;
            }
            var i_31 : u32 = adj_bond_0(_S934 + e_10);
            if((bonds_0[i_31].x) == k_71)
            {
                _S928 = work_0[w_alive_0() + i_31] != u32(0);
            }
            else
            {
                _S928 = false;
            }
            if(_S928)
            {
                gp_verdict_break_0(i_31, s_36, _S920, contact_26, axis_6, depth_5, radius_3, local_2);
            }
            e_10 = e_10 + u32(1);
        }
        j_15 = j_15 + u32(256);
    }
    if(!plug_4)
    {
        return;
    }
    device_group_barrier_0();
    if(t_20 == u32(0))
    {
        var _S936 : u32 = atomicLoad(&(atom_0[a_dirty_0() + s_36]));
        _S928 = _S936 != u32(0);
    }
    else
    {
        _S928 = false;
    }
    if(_S928)
    {
        var work_e_0 : f32 = read64_0(a_il_0(s_36) + u32(4), 1024.0f);
        var m_s_1 : f32 = r5_0.z;
        il_impulse_0(s_36, (bitcast<u32>((r4_0.w))), m_s_1, _S923, _S924, m_s_1 * (_S931 - sqrt(max(_S931 * _S931 - 2.0f * work_e_0 / m_s_1, 0.0f))));
        lp_0[_S922] = vec4<f32>(bodies_0[_S921 + u32(3)].xyz, 0.0f);
    }
    return;
}

fn gi_verdict_break_0( i_32 : u32,  s_37 : u32,  scale_5 : f32,  contact_27 : vec3<f32>,  depth_6 : f32,  local_3 : f32)
{
    var bond_16 : vec4<u32> = bonds_0[i_32];
    var b_89 : LpBond_0 = lp_bond_0(i_32);
    var r_33 : f32 = length(b_89.centroid_0 - contact_27);
    if(r_33 <= local_3)
    {
        return;
    }
    var near_1 : bool = r_33 <= depth_6;
    var energy_1 : bool;
    if((params_0.gi_mode_0) == u32(5))
    {
        energy_1 = true;
    }
    else
    {
        energy_1 = near_1;
    }
    var f_16 : f32;
    if(energy_1)
    {
        f_16 = params_0.gi_scale_0;
    }
    else
    {
        f_16 = scale_5;
    }
    var _S937 : u32 = bond_16.x;
    var _S938 : u32 = bond_16.y;
    var q_lin_16 : vec3<f32>;
    var q_ang_16 : vec3<f32>;
    st_force_1(b_89, _S937, _S938, u32(14), u32(0), &(q_lin_16), &(q_ang_16));
    q_lin_16 = q_lin_16 * vec3<f32>(f_16);
    q_ang_16 = q_ang_16 * vec3<f32>(f_16);
    if((params_0.load_model_0) == u32(1))
    {
        var b_lin_2 : vec3<f32>;
        var b_ang_2 : vec3<f32>;
        lp_force_1(b_89, _S937, _S938, u32(0), &(b_lin_2), &(b_ang_2));
        q_lin_16 = q_lin_16 + b_lin_2;
        q_ang_16 = q_ang_16 + b_ang_2;
    }
    var mat_5 : JointMaterial_0 = lp_material_0(b_89.law_0.ids_3.x);
    var idx_6 : vec4<f32> = failure_indices_0(mat_5, b_89.law_0, stress_measures_0(b_89.law_0, q_lin_16, q_ang_16), b_89.law_0.geom1_0.w);
    if((params_0.gi_mode_0) == u32(5))
    {
        energy_1 = true;
    }
    else
    {
        if((params_0.gi_mode_0) == u32(4))
        {
            energy_1 = !near_1;
        }
        else
        {
            energy_1 = false;
        }
    }
    var broken_1 : bool;
    if(energy_1)
    {
        broken_1 = gi_energy_breaks_0(mat_5, b_89.law_0, idx_6, q_lin_16, q_ang_16);
    }
    else
    {
        broken_1 = (max(max(idx_6.x, idx_6.y), max(idx_6.z, idx_6.w))) >= 1.0f;
    }
    if(broken_1)
    {
        work_0[w_alive_0() + i_32] = u32(0);
        var _S939 : u32 = atomicOr(&(atom_0[a_dirty_0() + s_37]), u32(1));
        var _S940 : u32 = a_counters_0();
        var _S941 : u32 = atomicAdd(&(atom_0[_S940]), u32(1));
        var _S942 : u32 = atomicAdd(&(atom_0[_S940 + u32(1)]), u32(1));
        event_broken_0(i_32);
        var _S943 : u32 = atomicAdd(&(atom_0[_S940 + u32(17)]), u32(1));
    }
    return;
}

fn gi_verdict_0( s_38 : u32,  t_21 : u32,  base_5 : u32,  count_4 : u32)
{
    if((params_0.gi_mode_0) >= u32(6))
    {
        gp_verdict_0(s_38, t_21, base_5, count_4);
        return;
    }
    var scale_6 : f32 = params_0.gi_scale_0;
    var scale_7 : f32;
    if((params_0.gi_mode_0) != u32(5))
    {
        var _S944 : f32 = gi_factor_0(s_38, t_21, base_5, count_4);
        var scale_8 : f32 = scale_6 * _S944;
        device_group_barrier_0();
        scale_7 = scale_8;
    }
    else
    {
        scale_7 = scale_6;
    }
    var _S945 : u32 = a_cs_0(s_38);
    var _S946 : u32 = atomicLoad(&(atom_0[_S945 + u32(11)]));
    var predicted_0 : bool = _S946 == u32(0);
    var local_4 : f32;
    if(predicted_0)
    {
        local_4 = lp_0[lp_body_0(s_38) + u32(4)].x;
    }
    else
    {
        local_4 = 0.0f;
    }
    var sq_1 : Quat_0;
    var s_origin_1 : vec3<f32>;
    structure_pose_4(s_38, u32(7) * s_38, &(sq_1), &(s_origin_1));
    var _S947 : u32 = lp_body_0(s_38);
    var contact_28 : vec3<f32> = rotate_0(conj_0(sq_1), lp_0[_S947 + u32(2)].xyz - s_origin_1);
    var _S948 : bool;
    if(!predicted_0)
    {
        _S948 = count_4 > u32(0);
    }
    else
    {
        _S948 = false;
    }
    var depth_7 : f32;
    if(_S948)
    {
        var u_17 : vec3<f32> = rotate_0(conj_0(sq_1), lp_0[_S947 + u32(3)].xyz);
        var _S949 : u32 = atomicLoad(&(atom_0[_S945 + u32(1)]));
        var _S950 : f32 = gi_depth_0(_S949 - u32(1), contact_28, u_17);
        depth_7 = _S950;
    }
    else
    {
        depth_7 = local_4;
    }
    device_group_barrier_0();
    var j_16 : u32 = t_21;
    loop
    {
        if(j_16 < count_4)
        {
        }
        else
        {
            break;
        }
        var k_72 : u32 = work_0[w_cs_list_0() + base_5 + j_16];
        var range_7 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * work_0[w_cs_list_0() + base_5 + j_16]];
        var _S951 : u32 = (bitcast<u32>((range_7.x)));
        var _S952 : u32 = (bitcast<u32>((range_7.y)));
        var e_11 : u32 = u32(0);
        loop
        {
            if(e_11 < _S952)
            {
            }
            else
            {
                break;
            }
            var i_33 : u32 = adj_bond_0(_S951 + e_11);
            if((bonds_0[i_33].x) == k_72)
            {
                _S948 = work_0[w_alive_0() + i_33] != u32(0);
            }
            else
            {
                _S948 = false;
            }
            if(_S948)
            {
                gi_verdict_break_0(i_33, s_38, scale_7, contact_28, depth_7, local_4);
            }
            e_11 = e_11 + u32(1);
        }
        j_16 = j_16 + u32(256);
    }
    return;
}

fn gi_break_0( i_34 : u32,  s_39 : u32,  scale_9 : f32,  contact_29 : vec3<f32>,  local_5 : f32)
{
    var bond_17 : vec4<u32> = bonds_0[i_34];
    var b_90 : LpBond_0 = lp_bond_0(i_34);
    if((length(b_90.centroid_0 - contact_29)) <= local_5)
    {
        return;
    }
    var _S953 : u32 = bond_17.x;
    var _S954 : u32 = bond_17.y;
    var q_lin_17 : vec3<f32>;
    var q_ang_17 : vec3<f32>;
    st_force_2(b_90, _S953, _S954, u32(14), u32(0), &(q_lin_17), &(q_ang_17));
    var _S955 : vec3<f32> = vec3<f32>(scale_9);
    q_lin_17 = q_lin_17 * _S955;
    q_ang_17 = q_ang_17 * _S955;
    if((params_0.load_model_0) == u32(1))
    {
        var b_lin_3 : vec3<f32>;
        var b_ang_3 : vec3<f32>;
        lp_force_2(b_90, _S953, _S954, u32(0), &(b_lin_3), &(b_ang_3));
        q_lin_17 = q_lin_17 + b_lin_3;
        q_ang_17 = q_ang_17 + b_ang_3;
    }
    var idx_7 : vec4<f32> = failure_indices_0(lp_material_0(b_90.law_0.ids_3.x), b_90.law_0, stress_measures_0(b_90.law_0, q_lin_17, q_ang_17), b_90.law_0.geom1_0.w);
    if((max(max(idx_7.x, idx_7.y), max(idx_7.z, idx_7.w))) >= 1.0f)
    {
        work_0[w_alive_0() + i_34] = u32(0);
        var _S956 : u32 = atomicOr(&(atom_0[a_dirty_0() + s_39]), u32(1));
        var _S957 : u32 = a_counters_0();
        var _S958 : u32 = atomicAdd(&(atom_0[_S957]), u32(1));
        var _S959 : u32 = atomicAdd(&(atom_0[_S957 + u32(1)]), u32(1));
        event_broken_0(i_34);
        var _S960 : u32 = atomicAdd(&(atom_0[_S957 + u32(17)]), u32(1));
    }
    return;
}

@compute
@workgroup_size(256, 1, 1)
fn fr_gi_solve(@builtin(workgroup_id) group_4 : vec3<u32>, @builtin(local_invocation_id) thread_7 : vec3<u32>)
{
    var _S961 : bool;
    var j3_1 : u32;
    var t_22 : u32 = thread_7.x;
    var _S962 : u32 = group_4.x;
    var _S963 : u32 = a_counters_0();
    var _S964 : u32 = atomicLoad(&(atom_0[_S963 + u32(18)]));
    var j_17 : u32;
    if(_S962 < _S964)
    {
        j_17 = u32(1);
    }
    else
    {
        j_17 = u32(0);
    }
    var _S965 : u32 = group_uniform_0(j_17, t_22);
    if(_S965 == u32(0))
    {
        return;
    }
    var s_40 : u32 = work_0[w_cs_bodies_0() + _S962];
    var _S966 : u32 = a_cs_0(work_0[w_cs_bodies_0() + _S962]);
    var base_6 : u32 = atomicLoad(&(atom_0[_S966 + u32(6)]));
    var count_5 : u32 = atomicLoad(&(atom_0[_S966 + u32(5)]));
    j_17 = t_22;
    loop
    {
        if(j_17 < count_5)
        {
        }
        else
        {
            break;
        }
        cs_load_0(work_0[w_cs_list_0() + base_6 + j_17], s_40);
        j_17 = j_17 + u32(256);
    }
    device_group_barrier_0();
    var j2_3 : u32 = t_22;
    loop
    {
        if(j2_3 < count_5)
        {
        }
        else
        {
            break;
        }
        var k_73 : u32 = work_0[w_cs_list_0() + base_6 + j2_3];
        var _S967 : u32 = st_f_0(work_0[w_cs_list_0() + base_6 + j2_3], u32(14));
        if((lp_0[_S967].w) == 0.0f)
        {
            var _S968 : bool = lp_factor_0(k_73);
            _S961 = !_S968;
        }
        else
        {
            _S961 = false;
        }
        if(_S961)
        {
            lp_0[_S967][i32(3)] = 1.0f;
            if((lp_intact_0(k_73)) != u32(0))
            {
                var _S969 : u32 = atomicOr(&(atom_0[_S963 + u32(3)]), u32(64));
            }
        }
        j2_3 = j2_3 + u32(256);
    }
    device_group_barrier_0();
    var _S970 : u32 = group_uniform_0(clamp(u32(2) * u32(ceil(32.0f * pow(f32(max(count_5, u32(1))), 0.3333333432674408f))), u32(256), params_0.gi_sweeps_0), t_22);
    var sweep_1 : u32 = u32(0);
    loop
    {
        if(sweep_1 < _S970)
        {
        }
        else
        {
            break;
        }
        j3_1 = t_22;
        loop
        {
            if(j3_1 < count_5)
            {
            }
            else
            {
                break;
            }
            st_sweep_0(work_0[w_cs_list_0() + base_6 + j3_1], u32(14), sweep_1 % u32(2), params_0.cs_c1_0, params_0.cs_c2_0);
            j3_1 = j3_1 + u32(256);
        }
        device_group_barrier_0();
        sweep_1 = sweep_1 + u32(1);
    }
    if((params_0.gi_mode_0) >= u32(3))
    {
        gi_verdict_0(s_40, t_22, base_6, count_5);
        return;
    }
    var scale_10 : f32 = params_0.gi_scale_0;
    var scale_11 : f32;
    if((params_0.gi_mode_0) == u32(2))
    {
        var _S971 : f32 = gi_factor_0(s_40, t_22, base_6, count_5);
        var scale_12 : f32 = scale_10 * _S971;
        device_group_barrier_0();
        scale_11 = scale_12;
    }
    else
    {
        scale_11 = scale_10;
    }
    var _S972 : u32 = atomicLoad(&(atom_0[_S966 + u32(11)]));
    var _S973 : f32;
    if(_S972 == u32(0))
    {
        _S973 = lp_0[lp_body_0(s_40) + u32(4)].x;
    }
    else
    {
        _S973 = 0.0f;
    }
    var sq_2 : Quat_0;
    var s_origin_2 : vec3<f32>;
    structure_pose_5(s_40, u32(7) * s_40, &(sq_2), &(s_origin_2));
    var _S974 : vec3<f32> = rotate_0(conj_0(sq_2), lp_0[lp_body_0(s_40) + u32(2)].xyz - s_origin_2);
    j3_1 = t_22;
    loop
    {
        if(j3_1 < count_5)
        {
        }
        else
        {
            break;
        }
        var k_74 : u32 = work_0[w_cs_list_0() + base_6 + j3_1];
        var range_8 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * work_0[w_cs_list_0() + base_6 + j3_1]];
        var _S975 : u32 = (bitcast<u32>((range_8.x)));
        var _S976 : u32 = (bitcast<u32>((range_8.y)));
        var e_12 : u32 = u32(0);
        loop
        {
            if(e_12 < _S976)
            {
            }
            else
            {
                break;
            }
            var i_35 : u32 = adj_bond_0(_S975 + e_12);
            if((bonds_0[i_35].x) == k_74)
            {
                _S961 = work_0[w_alive_0() + i_35] != u32(0);
            }
            else
            {
                _S961 = false;
            }
            if(_S961)
            {
                gi_break_0(i_35, s_40, scale_11, _S974, _S973);
            }
            e_12 = e_12 + u32(1);
        }
        j3_1 = j3_1 + u32(256);
    }
    return;
}

fn crushable_0( k_75 : u32) -> bool
{
    return (((bitcast<u32>((crush_tab_0[u32(2) * k_75 + u32(1)].z))) & (u32(1)))) != u32(0);
}

fn crush_flags_0( k_76 : u32) -> u32
{
    return (bitcast<u32>((crush_rw_0[k_76].w)));
}

fn crush_record_0( k_77 : u32,  step_7 : vec4<f32>,  cause_0 : u32)
{
    var st_6 : vec4<f32> = crush_rw_0[k_77];
    var flags_1 : u32 = (bitcast<u32>((crush_rw_0[k_77].w)));
    var flags_2 : u32;
    if((step_7.w) != 0.0f)
    {
        var _S977 : u32 = (((((flags_1 | (u32(1)))) | (u32(2)))) | (((cause_0 << (u32(4))))));
        var _S978 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(24)]), u32(1));
        flags_2 = _S977;
    }
    else
    {
        flags_2 = flags_1;
    }
    crush_rw_0[k_77] = vec4<f32>(step_7.x, max(st_6.y, step_7.y), max(st_6.z, step_7.z), (bitcast<f32>((flags_2))));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_blast(@builtin(global_invocation_id) id_87 : vec3<u32>)
{
    var k_78 : u32 = id_87.x;
    var _S979 : bool;
    if(k_78 >= (params_0.chunk_count_0))
    {
        _S979 = true;
    }
    else
    {
        _S979 = (crush_0.enabled_0) == u32(0);
    }
    if(_S979)
    {
        return;
    }
    var w_12 : vec4<f32> = crush_rw_0[crush_0.r_blast_0 + k_78];
    var _S980 : f32 = crush_rw_0[crush_0.r_blast_0 + k_78].x;
    if(!(_S980 > 0.0f))
    {
        _S979 = !((w_12.y) > 0.0f);
    }
    else
    {
        _S979 = false;
    }
    if(_S979)
    {
        _S979 = !((w_12.z) > 0.0f);
    }
    else
    {
        _S979 = false;
    }
    if(_S979)
    {
        return;
    }
    crush_rw_0[crush_0.r_blast_0 + k_78] = vec4<f32>(0.0f);
    if(!crushable_0(k_78))
    {
        _S979 = true;
    }
    else
    {
        _S979 = (((crush_flags_0(k_78)) & (u32(1)))) != u32(0);
    }
    if(_S979)
    {
        return;
    }
    var d_33 : f32 = crush_rw_0[k_78].x + _S980;
    var step_8 : vec4<f32>;
    if(d_33 >= 1.0f)
    {
        step_8 = vec4<f32>(1.0f, w_12.y, w_12.z, 1.0f);
    }
    else
    {
        step_8 = vec4<f32>(d_33, w_12.y, w_12.z, 0.0f);
    }
    crush_record_0(k_78, step_8, u32(3));
    return;
}

struct Sym_0
{
     d_34 : vec3<f32>,
     o_13 : vec3<f32>,
};

fn sym_zero_0() -> Sym_0
{
    var s_41 : Sym_0;
    var _S981 : vec3<f32> = vec3<f32>(0.0f);
    s_41.d_34 = _S981;
    s_41.o_13 = _S981;
    return s_41;
}

fn sym_outer_0( r_34 : vec3<f32>,  f_17 : vec3<f32>) -> Sym_0
{
    var s_42 : Sym_0;
    s_42.d_34 = r_34 * f_17;
    var _S982 : f32 = r_34.x;
    var _S983 : f32 = f_17.y;
    var _S984 : f32 = r_34.y;
    var _S985 : f32 = f_17.x;
    var _S986 : f32 = f_17.z;
    var _S987 : f32 = r_34.z;
    s_42.o_13 = vec3<f32>(0.5f) * vec3<f32>(_S982 * _S983 + _S984 * _S985, _S982 * _S986 + _S987 * _S985, _S984 * _S986 + _S987 * _S983);
    return s_42;
}

fn sym_add_0( a_19 : Sym_0,  b_91 : Sym_0) -> Sym_0
{
    var s_43 : Sym_0;
    s_43.d_34 = a_19.d_34 + b_91.d_34;
    s_43.o_13 = a_19.o_13 + b_91.o_13;
    return s_43;
}

fn add_load_0( w_13 : ptr<function, Sym_0>,  f_sum_0 : ptr<function, vec3<f32>>,  spread_0 : ptr<function, vec4<f32>>,  r_35 : vec3<f32>,  f_18 : vec3<f32>)
{
    (*w_13) = sym_add_0((*w_13), sym_outer_0(r_35, f_18));
    (*f_sum_0) = (*f_sum_0) + f_18;
    var m_7 : f32 = length(f_18);
    (*spread_0) = (*spread_0) + vec4<f32>(vec3<f32>(m_7) * r_35, m_7);
    return;
}

fn add_load_1( w_14 : ptr<function, Sym_0>,  f_sum_1 : ptr<function, vec3<f32>>,  spread_1 : ptr<function, vec4<f32>>,  r_36 : vec3<f32>,  f_19 : vec3<f32>)
{
    (*w_14) = sym_add_0((*w_14), sym_outer_0(r_36, f_19));
    (*f_sum_1) = (*f_sum_1) + f_19;
    var m_8 : f32 = length(f_19);
    (*spread_1) = (*spread_1) + vec4<f32>(vec3<f32>(m_8) * r_36, m_8);
    return;
}

fn flow_virial_0( k_79 : u32,  q_40 : Quat_0,  origin_17 : vec3<f32>,  centre_1 : vec3<f32>,  wf_0 : ptr<function, Sym_0>,  total_0 : ptr<function, f32>)
{
    (*wf_0) = sym_zero_0();
    (*total_0) = 0.0f;
    var adj_0 : vec4<f32> = crush_tab_0[crush_0.t_adj_0 + k_79];
    var first_2 : u32 = (bitcast<u32>((adj_0.x)));
    var _S988 : u32 = (bitcast<u32>((adj_0.y)));
    var j_18 : u32 = first_2;
    loop
    {
        if(j_18 < (first_2 + _S988))
        {
        }
        else
        {
            break;
        }
        var bi_0 : u32 = (bitcast<u32>((crush_tab_0[crush_0.t_list_0 + j_18 / u32(4)][j_18 % u32(4)])));
        if(work_0[w_alive_0() + bi_0] == u32(0))
        {
            j_18 = j_18 + u32(1);
            continue;
        }
        var l_8 : f32 = crush_rw_0[crush_0.r_flow_0 + bi_0 / u32(4)][bi_0 % u32(4)];
        if(!((crush_rw_0[crush_0.r_flow_0 + bi_0 / u32(4)][bi_0 % u32(4)]) > 0.0f))
        {
            j_18 = j_18 + u32(1);
            continue;
        }
        var r_37 : vec3<f32> = origin_17 + rotate_0(q_40, crush_tab_0[crush_0.t_bonds_0 + bi_0].xyz) - centre_1;
        var n_9 : vec3<f32> = rotate_0(q_40, crush_tab_0[crush_0.t_normal_0 + bi_0].xyz);
        var out_n_0 : vec3<f32>;
        if((dot(n_9, r_37)) >= 0.0f)
        {
            out_n_0 = n_9;
        }
        else
        {
            out_n_0 = (vec3<f32>(0) - n_9);
        }
        (*wf_0) = sym_add_0((*wf_0), sym_outer_0(r_37, vec3<f32>(- l_8) * out_n_0));
        (*total_0) = (*total_0) + l_8;
        j_18 = j_18 + u32(1);
    }
    return;
}

fn bond_centroid_0( k_80 : u32,  q_41 : Quat_0,  origin_18 : vec3<f32>,  centre_2 : vec3<f32>) -> vec4<f32>
{
    var adj_1 : vec4<f32> = crush_tab_0[crush_0.t_adj_0 + k_80];
    var first_3 : u32 = (bitcast<u32>((adj_1.x)));
    var _S989 : u32 = (bitcast<u32>((adj_1.y)));
    var _S990 : vec3<f32> = vec3<f32>(0.0f);
    var j_19 : u32 = first_3;
    var sum_6 : vec3<f32> = _S990;
    var area_1 : f32 = 0.0f;
    loop
    {
        if(j_19 < (first_3 + _S989))
        {
        }
        else
        {
            break;
        }
        var bi_1 : u32 = (bitcast<u32>((crush_tab_0[crush_0.t_list_0 + j_19 / u32(4)][j_19 % u32(4)])));
        if(work_0[w_alive_0() + bi_1] == u32(0))
        {
            j_19 = j_19 + u32(1);
            continue;
        }
        var bc_0 : vec4<f32> = crush_tab_0[crush_0.t_bonds_0 + bi_1];
        var _S991 : f32 = bc_0.w;
        var area_2 : f32 = area_1 + _S991;
        sum_6 = sum_6 + vec3<f32>(_S991) * (origin_18 + rotate_0(q_41, bc_0.xyz) - centre_2);
        area_1 = area_2;
        j_19 = j_19 + u32(1);
    }
    if(area_1 > 0.0f)
    {
        sum_6 = sum_6 / vec3<f32>(area_1);
    }
    else
    {
        sum_6 = _S990;
    }
    return vec4<f32>(sum_6, area_1);
}

fn balanced_0( w_15 : Sym_0,  f_20 : vec3<f32>,  spread_2 : vec4<f32>,  bonds_1 : vec4<f32>) -> Sym_0
{
    var at_31 : vec3<f32>;
    if((bonds_1.w) > 0.0f)
    {
        at_31 = bonds_1.xyz;
    }
    else
    {
        var _S992 : f32 = spread_2.w;
        if(_S992 > 0.0f)
        {
            at_31 = spread_2.xyz / vec3<f32>(_S992);
        }
        else
        {
            at_31 = vec3<f32>(0.0f);
        }
    }
    return sym_add_0(w_15, sym_outer_0(at_31, (vec3<f32>(0) - f_20)));
}

fn sym_norm2_0( s_44 : Sym_0) -> f32
{
    var _S993 : vec3<f32> = s_44.d_34;
    var _S994 : vec3<f32> = s_44.o_13;
    return dot(_S993, _S993) + 2.0f * dot(_S994, _S994);
}

fn crush_invariants_0( v_20 : Sym_0,  volume_0 : f32) -> vec2<f32>
{
    var inv_4 : f32 = 1.0f / volume_0;
    var xx_0 : f32 = v_20.d_34.x * inv_4;
    var yy_0 : f32 = v_20.d_34.y * inv_4;
    var zz_0 : f32 = v_20.d_34.z * inv_4;
    var xy_0 : f32 = v_20.o_13.x * inv_4;
    var xz_0 : f32 = v_20.o_13.y * inv_4;
    var yz_0 : f32 = v_20.o_13.z * inv_4;
    var p_29 : f32 = - (xx_0 + yy_0 + zz_0) / 3.0f;
    var dx_0 : f32 = xx_0 + p_29;
    var dy_0 : f32 = yy_0 + p_29;
    var dz_0 : f32 = zz_0 + p_29;
    return vec2<f32>(p_29, sqrt(1.5f * max(dx_0 * dx_0 + dy_0 * dy_0 + dz_0 * dz_0 + 2.0f * (xy_0 * xy_0 + xz_0 * xz_0 + yz_0 * yz_0), 0.0f)));
}

fn crush_excess_0( pq_0 : vec2<f32>,  m0_0 : vec4<f32>) -> f32
{
    var _S995 : f32 = pq_0.x;
    if(!(_S995 > 0.0f))
    {
        return 0.0f;
    }
    var _S996 : f32 = max(pq_0.y - (m0_0.y + m0_0.z * _S995), _S995 - m0_0.x);
    var _S997 : f32;
    if(_S996 > 0.0f)
    {
        _S997 = _S996;
    }
    else
    {
        _S997 = 0.0f;
    }
    return _S997;
}

fn crush_two_0( a_20 : Sym_0,  dt_a_0 : f32,  b_92 : Sym_0,  dt_b_0 : f32,  k_81 : u32,  damage_2 : f32) -> vec4<f32>
{
    var _S998 : u32 = u32(2) * k_81;
    var m0_1 : vec4<f32> = crush_tab_0[_S998];
    var m1_1 : vec4<f32> = crush_tab_0[_S998 + u32(1)];
    var _S999 : f32 = m1_1.y;
    var pa_4 : vec2<f32> = crush_invariants_0(a_20, _S999);
    var pb_5 : vec2<f32> = crush_invariants_0(b_92, _S999);
    var ea_0 : f32 = crush_excess_0(pa_4, m0_1);
    var _S1000 : bool = dt_b_0 > 0.0f;
    var eb_0 : f32;
    if(_S1000)
    {
        eb_0 = crush_excess_0(pb_5, m0_1);
    }
    else
    {
        eb_0 = 0.0f;
    }
    var d_35 : f32 = damage_2 + (ea_0 * ea_0 * dt_a_0 + eb_0 * eb_0 * dt_b_0) / (m1_1.x * m0_1.w);
    var peak_2 : vec2<f32>;
    if(_S1000)
    {
        peak_2 = max(pa_4, pb_5);
    }
    else
    {
        peak_2 = pa_4;
    }
    if(d_35 >= 1.0f)
    {
        return vec4<f32>(1.0f, peak_2, 1.0f);
    }
    return vec4<f32>(d_35, peak_2, 0.0f);
}

fn crush_loads_flow_0( k_82 : u32)
{
    var slot_24 : u32 = body_of_0(k_82);
    var b_93 : u32 = u32(7) * slot_24;
    var q_42 : Quat_0;
    var origin_19 : vec3<f32>;
    structure_pose_4(slot_24, b_93, &(q_42), &(origin_19));
    var _S1001 : u32 = u32(4) * k_82;
    var c0_7 : vec4<f32> = chunks_0[_S1001];
    var _S1002 : vec4<f32> = chunks_0[_S1001 + u32(3)];
    var centre_3 : vec3<f32> = origin_19 + rotate_0(q_42, c0_7.xyz);
    var inv_mass_9 : f32 = bodies_0[b_93].w;
    var _S1003 : f32;
    if(inv_mass_9 > 0.0f)
    {
        _S1003 = 1.0f / inv_mass_9;
    }
    else
    {
        _S1003 = float_bits_0(u32(2139095040));
    }
    var dt_2 : f32 = params_0.dt_0;
    var _S1004 : Sym_0 = sym_zero_0();
    var wa_0 : Sym_0 = _S1004;
    var _S1005 : vec3<f32> = vec3<f32>(0.0f);
    var fa_0 : vec3<f32> = _S1005;
    var _S1006 : vec4<f32> = vec4<f32>(0.0f);
    var sa_0 : vec4<f32> = _S1006;
    var wb_0 : Sym_0 = _S1004;
    var fb_1 : vec3<f32> = _S1005;
    var sb_4 : vec4<f32> = _S1006;
    var _S1007 : u32 = sort_0[k_82];
    var _S1008 : u32 = sort_0[params_0.chunk_count_0 + u32(1) + k_82];
    var tau_5 : f32 = 0.0f;
    var i_36 : u32 = u32(0);
    loop
    {
        if(i_36 < _S1008)
        {
        }
        else
        {
            break;
        }
        var r_38 : Record_std430_0 = manifolds_0[_S1007 + i_36];
        var _S1009 : vec3<f32> = r_38.impulse_0.xyz;
        var j_20 : f32 = length(_S1009);
        if(j_20 == 0.0f)
        {
            i_36 = i_36 + u32(1);
            continue;
        }
        var m_other_2 : f32 = r_38.other_0.x;
        var m_9 : f32;
        if(isinf_0(_S1003))
        {
            if(isinf_0(m_other_2))
            {
                m_9 = c0_7.w;
            }
            else
            {
                m_9 = m_other_2;
            }
        }
        else
        {
            if(isinf_0(m_other_2))
            {
                m_9 = _S1003;
            }
            else
            {
                m_9 = _S1003 * m_other_2 / (_S1003 + m_other_2);
            }
        }
        var _S1010 : f32 = r_38.impulse_0.w;
        var _S1011 : f32 = min(j_20, 2.0f * m_9 * max(_S1010 - params_0.band_0, 0.0f));
        var rr_0 : vec3<f32> = r_38.point_0.xyz - centre_3;
        var dir_1 : vec3<f32> = _S1009 / vec3<f32>(j_20);
        if(_S1011 < j_20)
        {
            add_load_0(&(wa_0), &(fa_0), &(sa_0), rr_0, dir_1 * vec3<f32>(((j_20 - _S1011) / dt_2)));
        }
        var tau_6 : f32;
        if(_S1011 > 0.0f)
        {
            var _S1012 : f32 = _S1002.y;
            var duration_2 : f32 = hertz_duration_0(m_9, min(r_38.other_0.z, _S1002.z), 1.0f / ((1.0f - _S1012 * _S1012) / _S1002.x + 1.0f / r_38.other_0.y), _S1010);
            add_load_0(&(wb_0), &(fb_1), &(sb_4), rr_0, dir_1 * vec3<f32>((3.14159274101257324f * _S1011 / (2.0f * duration_2))));
            tau_6 = max(tau_5, min(duration_2, dt_2));
        }
        else
        {
            tau_6 = tau_5;
        }
        tau_5 = tau_6;
        i_36 = i_36 + u32(1);
    }
    var from_4 : u32 = frame_parity_0();
    var _S1013 : u32 = w_pulses_0() + _S1001 + u32(2) * from_4;
    var _S1014 : u32 = work_0[_S1013 + u32(1)];
    var _S1015 : u32 = l_pool_0(from_4) + u32(3) * work_0[_S1013];
    var p_30 : u32 = u32(0);
    loop
    {
        if(p_30 < _S1014)
        {
        }
        else
        {
            break;
        }
        var _S1016 : u32 = _S1015 + u32(3) * p_30;
        var bb_0 : vec4<f32> = loads_0[_S1016 + u32(1)];
        var c_36 : vec4<f32> = loads_0[_S1016 + u32(2)];
        var mean_2 : f32 = pulse_mean_0(loads_0[_S1016].x, loads_0[_S1016].y, loads_0[_S1016].z, loads_0[_S1016].w, loads_0[_S1016 + u32(1)].w, dt_2);
        if(mean_2 != 0.0f)
        {
            add_load_0(&(wa_0), &(fa_0), &(sa_0), bb_0.xyz - centre_3, c_36.xyz * vec3<f32>(mean_2));
        }
        p_30 = p_30 + u32(1);
    }
    var wf_1 : Sym_0;
    var flow_total_0 : f32;
    flow_virial_0(k_82, q_42, origin_19, centre_3, &(wf_1), &(flow_total_0));
    var contact_30 : bool;
    if((sa_0.w) > 0.0f)
    {
        contact_30 = true;
    }
    else
    {
        contact_30 = (sb_4.w) > 0.0f;
    }
    var _S1017 : bool;
    if(!contact_30)
    {
        _S1017 = !(flow_total_0 > 0.0f);
    }
    else
    {
        _S1017 = false;
    }
    if(_S1017)
    {
        return;
    }
    var _S1018 : Sym_0 = wf_1;
    var _S1019 : Sym_0 = wf_1;
    var peak_contact_0 : Sym_0;
    var base_7 : Sym_0;
    var peak_3 : Sym_0;
    if(contact_30)
    {
        var bonds_2 : vec4<f32> = bond_centroid_0(k_82, q_42, origin_19, centre_3);
        var _S1020 : Sym_0 = sym_add_0(balanced_0(wa_0, fa_0, sa_0, bonds_2), wf_1);
        var peak_contact_1 : Sym_0 = balanced_0(sym_add_0(wa_0, wb_0), fa_0 + fb_1, sa_0 + sb_4, bonds_2);
        var _S1021 : Sym_0 = sym_add_0(peak_contact_1, wf_1);
        peak_contact_0 = peak_contact_1;
        base_7 = _S1020;
        peak_3 = _S1021;
    }
    else
    {
        peak_contact_0 = _S1004;
        base_7 = _S1018;
        peak_3 = _S1019;
    }
    var cause_1 : u32;
    if((sym_norm2_0(wf_1)) >= (sym_norm2_0(peak_contact_0)))
    {
        cause_1 = u32(4);
    }
    else
    {
        cause_1 = u32(1);
    }
    crush_record_0(k_82, crush_two_0(base_7, dt_2 - tau_5, peak_3, tau_5, k_82, crush_rw_0[k_82].x), cause_1);
    return;
}

fn sym_rotated_0( q_43 : Quat_0,  d_36 : vec3<f32>,  o_14 : vec3<f32>) -> Sym_0
{
    var _S1022 : f32 = o_14.x;
    var _S1023 : f32 = o_14.y;
    var _S1024 : f32 = o_14.z;
    var c0_8 : vec3<f32> = rotate_0(q_43, vec3<f32>(1.0f, 0.0f, 0.0f));
    var c1_6 : vec3<f32> = rotate_0(q_43, vec3<f32>(0.0f, 1.0f, 0.0f));
    var c2_7 : vec3<f32> = rotate_0(q_43, vec3<f32>(0.0f, 0.0f, 1.0f));
    var r_39 : mat3x3<f32> = mat3x3<f32>(c0_8.x, c1_6.x, c2_7.x, c0_8.y, c1_6.y, c2_7.y, c0_8.z, c1_6.z, c2_7.z);
    var w_16 : mat3x3<f32> = (((transpose(r_39)) * ((((mat3x3<f32>(d_36.x, _S1022, _S1023, _S1022, d_36.y, _S1024, _S1023, _S1024, d_36.z)) * (r_39))))));
    var out_s_0 : Sym_0;
    out_s_0.d_34 = vec3<f32>(w_16[i32(0)][i32(0)], w_16[i32(1)][i32(1)], w_16[i32(2)][i32(2)]);
    out_s_0.o_13 = vec3<f32>(w_16[i32(0)][i32(1)], w_16[i32(0)][i32(2)], w_16[i32(1)][i32(2)]);
    return out_s_0;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_loads(@builtin(global_invocation_id) id_88 : vec3<u32>)
{
    var k_83 : u32 = id_88.x;
    var _S1025 : bool;
    if(k_83 >= (params_0.chunk_count_0))
    {
        _S1025 = true;
    }
    else
    {
        _S1025 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1025)
    {
        _S1025 = true;
    }
    else
    {
        _S1025 = !crushable_0(k_83);
    }
    if(_S1025)
    {
        _S1025 = true;
    }
    else
    {
        _S1025 = (((crush_flags_0(k_83)) & (u32(1)))) != u32(0);
    }
    if(_S1025)
    {
        return;
    }
    if((crush_0.flow_0) != u32(0))
    {
        crush_loads_flow_0(k_83);
        return;
    }
    var count_6 : u32 = sort_0[params_0.chunk_count_0 + u32(1) + k_83];
    var from_5 : u32 = frame_parity_0();
    var _S1026 : u32 = u32(4) * k_83;
    var _S1027 : u32 = w_pulses_0() + _S1026 + u32(2) * from_5;
    var off_1 : u32 = work_0[_S1027];
    var carried_1 : u32 = work_0[_S1027 + u32(1)];
    if(count_6 == u32(0))
    {
        _S1025 = carried_1 == u32(0);
    }
    else
    {
        _S1025 = false;
    }
    if(_S1025)
    {
        _S1025 = (crush_0.bond_virial_0) == u32(0);
    }
    else
    {
        _S1025 = false;
    }
    if(_S1025)
    {
        return;
    }
    var slot_25 : u32 = body_of_0(k_83);
    var b_94 : u32 = u32(7) * slot_25;
    var q_44 : Quat_0;
    var origin_20 : vec3<f32>;
    structure_pose_5(slot_25, b_94, &(q_44), &(origin_20));
    var c0_9 : vec4<f32> = chunks_0[_S1026];
    var _S1028 : vec4<f32> = chunks_0[_S1026 + u32(3)];
    var centre_4 : vec3<f32> = origin_20 + rotate_0(q_44, c0_9.xyz);
    var inv_mass_10 : f32 = bodies_0[b_94].w;
    var _S1029 : f32;
    if(inv_mass_10 > 0.0f)
    {
        _S1029 = 1.0f / inv_mass_10;
    }
    else
    {
        _S1029 = float_bits_0(u32(2139095040));
    }
    var dt_3 : f32 = params_0.dt_0;
    var _S1030 : Sym_0 = sym_zero_0();
    var wa_1 : Sym_0 = _S1030;
    var _S1031 : vec3<f32> = vec3<f32>(0.0f);
    var fa_1 : vec3<f32> = _S1031;
    var _S1032 : vec4<f32> = vec4<f32>(0.0f);
    var sa_1 : vec4<f32> = _S1032;
    var wb_1 : Sym_0 = _S1030;
    var fb_2 : vec3<f32> = _S1031;
    var sb_5 : vec4<f32> = _S1032;
    var _S1033 : u32 = sort_0[k_83];
    var tau_7 : f32 = 0.0f;
    var i_37 : u32 = u32(0);
    loop
    {
        if(i_37 < count_6)
        {
        }
        else
        {
            break;
        }
        var r_40 : Record_std430_0 = manifolds_0[_S1033 + i_37];
        var _S1034 : vec3<f32> = r_40.impulse_0.xyz;
        var j_21 : f32 = length(_S1034);
        if(j_21 == 0.0f)
        {
            i_37 = i_37 + u32(1);
            continue;
        }
        var m_other_3 : f32 = r_40.other_0.x;
        var m_10 : f32;
        if(isinf_0(_S1029))
        {
            if(isinf_0(m_other_3))
            {
                m_10 = c0_9.w;
            }
            else
            {
                m_10 = m_other_3;
            }
        }
        else
        {
            if(isinf_0(m_other_3))
            {
                m_10 = _S1029;
            }
            else
            {
                m_10 = _S1029 * m_other_3 / (_S1029 + m_other_3);
            }
        }
        var _S1035 : f32 = r_40.impulse_0.w;
        var _S1036 : f32 = min(j_21, 2.0f * m_10 * max(_S1035 - params_0.band_0, 0.0f));
        var rr_1 : vec3<f32> = r_40.point_0.xyz - centre_4;
        var dir_2 : vec3<f32> = _S1034 / vec3<f32>(j_21);
        if(_S1036 < j_21)
        {
            add_load_1(&(wa_1), &(fa_1), &(sa_1), rr_1, dir_2 * vec3<f32>(((j_21 - _S1036) / dt_3)));
        }
        var tau_8 : f32;
        if(_S1036 > 0.0f)
        {
            var _S1037 : f32 = _S1028.y;
            var duration_3 : f32 = hertz_duration_0(m_10, min(r_40.other_0.z, _S1028.z), 1.0f / ((1.0f - _S1037 * _S1037) / _S1028.x + 1.0f / r_40.other_0.y), _S1035);
            add_load_1(&(wb_1), &(fb_2), &(sb_5), rr_1, dir_2 * vec3<f32>((3.14159274101257324f * _S1036 / (2.0f * duration_3))));
            tau_8 = max(tau_7, min(duration_3, dt_3));
        }
        else
        {
            tau_8 = tau_7;
        }
        tau_7 = tau_8;
        i_37 = i_37 + u32(1);
    }
    var _S1038 : u32 = l_pool_0(from_5) + u32(3) * off_1;
    var p_31 : u32 = u32(0);
    loop
    {
        if(p_31 < carried_1)
        {
        }
        else
        {
            break;
        }
        var _S1039 : u32 = _S1038 + u32(3) * p_31;
        var bb_1 : vec4<f32> = loads_0[_S1039 + u32(1)];
        var c_37 : vec4<f32> = loads_0[_S1039 + u32(2)];
        var mean_3 : f32 = pulse_mean_0(loads_0[_S1039].x, loads_0[_S1039].y, loads_0[_S1039].z, loads_0[_S1039].w, loads_0[_S1039 + u32(1)].w, dt_3);
        if(mean_3 != 0.0f)
        {
            add_load_1(&(wa_1), &(fa_1), &(sa_1), bb_1.xyz - centre_4, c_37.xyz * vec3<f32>(mean_3));
        }
        p_31 = p_31 + u32(1);
    }
    if((crush_0.bond_virial_0) != u32(0))
    {
        var _S1040 : u32 = u32(2) * k_83;
        var v_21 : Sym_0 = sym_rotated_0(q_44, crush_rw_0[crush_0.r_virial_0 + _S1040].xyz, crush_rw_0[crush_0.r_virial_0 + _S1040 + u32(1)].xyz);
        crush_record_0(k_83, crush_two_0(sym_add_0(wa_1, v_21), dt_3 - tau_7, sym_add_0(sym_add_0(wa_1, wb_1), v_21), tau_7, k_83, crush_rw_0[k_83].x), u32(1));
        return;
    }
    if(!((sa_1.w) > 0.0f))
    {
        _S1025 = !((sb_5.w) > 0.0f);
    }
    else
    {
        _S1025 = false;
    }
    if(_S1025)
    {
        return;
    }
    var bonds_3 : vec4<f32> = bond_centroid_0(k_83, q_44, origin_20, centre_4);
    crush_record_0(k_83, crush_two_0(balanced_0(wa_1, fa_1, sa_1, bonds_3), dt_3 - tau_7, balanced_0(sym_add_0(wa_1, wb_1), fa_1 + fb_2, sa_1 + sb_5, bonds_3), tau_7, k_83, crush_rw_0[k_83].x), u32(1));
    return;
}

fn a_cover_0() -> u32
{
    return a_moved_0() + u32(2) * params_0.ev_moved_cap_0 + params_0.chunk_count_0;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_patch(@builtin(global_invocation_id) id_89 : vec3<u32>)
{
    var b_95 : u32 = id_89.x;
    var _S1041 : bool;
    if(b_95 >= (params_0.body_count_0))
    {
        _S1041 = true;
    }
    else
    {
        _S1041 = (params_0.shot_count_0) == u32(0);
    }
    if(_S1041)
    {
        _S1041 = true;
    }
    else
    {
        _S1041 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1041)
    {
        return;
    }
    var bill_0 : u32 = crush_0.r_bill_0 + u32(4) * b_95;
    var _S1042 : vec4<f32> = vec4<f32>(0.0f);
    crush_rw_0[bill_0] = _S1042;
    var _S1043 : u32 = bill_0 + u32(3);
    crush_rw_0[_S1043] = _S1042;
    var shot_12 : u32;
    var _S1044 : bool = struck_2(b_95, &(shot_12));
    if(!_S1044)
    {
        return;
    }
    var _S1045 : u32 = a_strike_0() + u32(9) * b_95;
    var k_84 : u32 = atomicLoad(&(atom_0[_S1045 + u32(8)]));
    var _S1046 : u32 = atomicLoad(&(atom_0[_S1045 + u32(6)]));
    var t_in_13 : f32 = (bitcast<f32>((_S1046)));
    if(!(t_in_13 <= (params_0.dt_0)))
    {
        _S1041 = true;
    }
    else
    {
        _S1041 = k_84 == u32(4294967295);
    }
    if(_S1041)
    {
        return;
    }
    var st_7 : u32 = strike_at_0(b_95);
    var s0_5 : vec4<f32> = frames_0[st_7];
    var _S1047 : vec3<f32> = frames_0[st_7 + u32(1)].xyz;
    var speed_17 : f32 = length(_S1047);
    var d_37 : vec3<f32> = _S1047 / vec3<f32>(max(speed_17, 9.999999960041972e-13f));
    var info_4 : vec4<f32> = shots_0[u32(5) * shot_12];
    var radius_4 : f32 = shot_lead_0(shot_12, d_37);
    var _S1048 : f32 = max(info_4.z, 0.00100000004749745f);
    var m_imp_1 : f32 = info_4.w;
    var inv_mass_11 : f32 = bodies_0[u32(7) * b_95].w;
    var _S1049 : bool = inv_mass_11 == 0.0f;
    var m_body_2 : f32;
    if(_S1049)
    {
        m_body_2 = 0.0f;
    }
    else
    {
        m_body_2 = 1.0f / inv_mass_11;
    }
    var m_eff_10 : f32;
    if(_S1049)
    {
        m_eff_10 = m_imp_1;
    }
    else
    {
        m_eff_10 = m_imp_1 * m_body_2 / (m_imp_1 + m_body_2);
    }
    var modulus_2 : f32 = 1.0f / (1.0f / shots_0[u32(5) * shot_12 + u32(1)].x + 1.0f / geometry_0[u32(3) * k_84 + u32(1)].w);
    var _S1050 : f32 = max(speed_17, 0.00100000004749745f);
    var tau_9 : f32 = 2.86999988555908203f * pow(m_eff_10 * m_eff_10 / (_S1048 * modulus_2 * modulus_2 * _S1050), 0.20000000298023224f);
    var force_5 : f32 = m_eff_10 * speed_17 / tau_9;
    var contact_31 : vec3<f32> = s0_5.xyz + _S1047 * vec3<f32>(t_in_13) + d_37 * vec3<f32>(radius_4);
    var delta_6 : f32 = pow(15.0f * m_eff_10 * _S1050 * _S1050 / (16.0f * modulus_2 * sqrt(_S1048)), 0.40000000596046448f);
    var a_h_0 : f32 = sqrt(radius_4 * delta_6);
    var p_cap_0 : f32;
    if(crushable_0(k_84))
    {
        p_cap_0 = crush_tab_0[u32(2) * k_84].x;
    }
    else
    {
        p_cap_0 = 0.0f;
    }
    var a_p_0 : f32;
    if(p_cap_0 > 0.0f)
    {
        a_p_0 = sqrt(force_5 / (3.14159274101257324f * p_cap_0));
    }
    else
    {
        a_p_0 = 0.0f;
    }
    var _S1051 : f32 = min(radius_4, max(a_h_0, a_p_0));
    var _S1052 : f32 = max(delta_6, radius_4 - sqrt(max(radius_4 * radius_4 - _S1051 * _S1051, 0.0f)));
    crush_rw_0[bill_0 + u32(1)] = vec4<f32>(contact_31, radius_4);
    crush_rw_0[bill_0 + u32(2)] = vec4<f32>(d_37, _S1051);
    crush_rw_0[_S1043] = vec4<f32>(force_5, tau_9, _S1052, f32(k_84 + u32(1)));
    var _S1053 : u32 = a_cover_0() + u32(128) * b_95;
    var s_45 : u32 = u32(0);
    loop
    {
        if(s_45 < u32(64))
        {
        }
        else
        {
            break;
        }
        var _S1054 : u32 = _S1053 + u32(2) * s_45;
        atomicStore(&(atom_0[_S1054]), u32(4294967295));
        atomicStore(&(atom_0[_S1054 + u32(1)]), u32(4294967295));
        s_45 = s_45 + u32(1);
    }
    return;
}

fn cover_patch_0( k_85 : u32,  b_96 : ptr<function, u32>,  p1_0 : ptr<function, vec4<f32>>,  p2_2 : ptr<function, vec4<f32>>) -> bool
{
    (*b_96) = body_of_0(k_85);
    var _S1055 : vec4<f32> = vec4<f32>(0.0f);
    (*p1_0) = _S1055;
    (*p2_2) = _S1055;
    var shot_13 : u32;
    var _S1056 : bool;
    if(!struck_2((*b_96), &(shot_13)))
    {
        _S1056 = true;
    }
    else
    {
        _S1056 = (((crush_flags_0(k_85)) & (u32(1)))) != u32(0);
    }
    if(_S1056)
    {
        return false;
    }
    var bill_1 : u32 = crush_0.r_bill_0 + u32(4) * (*b_96);
    if((crush_rw_0[bill_1 + u32(3)].w) == 0.0f)
    {
        return false;
    }
    (*p1_0) = crush_rw_0[bill_1 + u32(1)];
    (*p2_2) = crush_rw_0[bill_1 + u32(2)];
    return true;
}

fn cover_offset_0( s_46 : u32,  d_38 : vec3<f32>,  a_21 : f32,  rho_0 : ptr<function, f32>) -> vec3<f32>
{
    var ring_2 : u32 = s_46 / u32(8);
    var sector_0 : u32 = s_46 % u32(8);
    (*rho_0) = a_21 * sqrt((f32(ring_2) + 0.5f) / 8.0f);
    var theta_1 : f32 = 6.28318548202514648f * (f32(sector_0) + 0.5f * f32((ring_2 & (u32(1))))) / 8.0f;
    var e_13 : vec3<f32>;
    if((abs(d_38.x)) < 0.57735002040863037f)
    {
        e_13 = vec3<f32>(1.0f, 0.0f, 0.0f);
    }
    else
    {
        if((abs(d_38.y)) < 0.57735002040863037f)
        {
            e_13 = vec3<f32>(0.0f, 1.0f, 0.0f);
        }
        else
        {
            e_13 = vec3<f32>(0.0f, 0.0f, 1.0f);
        }
    }
    var u_18 : vec3<f32> = normalize(cross(d_38, e_13));
    return vec3<f32>((*rho_0)) * (vec3<f32>(cos(theta_1)) * u_18 + vec3<f32>(sin(theta_1)) * cross(d_38, u_18));
}

fn cover_offset_1( s_47 : u32,  d_39 : vec3<f32>,  a_22 : f32,  rho_1 : ptr<function, f32>) -> vec3<f32>
{
    var ring_3 : u32 = s_47 / u32(8);
    var sector_1 : u32 = s_47 % u32(8);
    (*rho_1) = a_22 * sqrt((f32(ring_3) + 0.5f) / 8.0f);
    var theta_2 : f32 = 6.28318548202514648f * (f32(sector_1) + 0.5f * f32((ring_3 & (u32(1))))) / 8.0f;
    var e_14 : vec3<f32>;
    if((abs(d_39.x)) < 0.57735002040863037f)
    {
        e_14 = vec3<f32>(1.0f, 0.0f, 0.0f);
    }
    else
    {
        if((abs(d_39.y)) < 0.57735002040863037f)
        {
            e_14 = vec3<f32>(0.0f, 1.0f, 0.0f);
        }
        else
        {
            e_14 = vec3<f32>(0.0f, 0.0f, 1.0f);
        }
    }
    var u_19 : vec3<f32> = normalize(cross(d_39, e_14));
    return vec3<f32>((*rho_1)) * (vec3<f32>(cos(theta_2)) * u_19 + vec3<f32>(sin(theta_2)) * cross(d_39, u_19));
}

fn cover_depth_0( k_86 : u32,  s_48 : u32,  contact_32 : vec3<f32>,  d_40 : vec3<f32>,  a_23 : f32,  radius_5 : f32) -> f32
{
    var rho_2 : f32;
    var _S1057 : f32 = 2.0f * radius_5;
    var _S1058 : vec3<f32> = contact_32 + cover_offset_0(s_48, d_40, a_23, &(rho_2)) - d_40 * vec3<f32>(_S1057);
    var q_45 : Quat_0;
    var _S1059 : vec3<f32> = chunk_box_world_2(k_86, &(q_45));
    var _S1060 : u32 = u32(3) * k_86;
    var _S1061 : Quat_0 = normalized_0(quat_mul_0(q_45, quat_of_0(geometry_0[_S1060 + u32(2)])));
    var _S1062 : vec3<f32> = geometry_0[_S1060 + u32(1)].xyz;
    var t0_3 : f32 = -1.00000001504746622e+30f;
    var t1_4 : f32 = 1.00000001504746622e+30f;
    var ax_3 : u32 = u32(0);
    loop
    {
        if(ax_3 < u32(3))
        {
        }
        else
        {
            break;
        }
        var e_15 : vec3<f32> = vec3<f32>(0.0f);
        e_15[ax_3] = 1.0f;
        var axis_7 : vec3<f32> = rotate_0(_S1061, e_15);
        var o_15 : f32 = dot(_S1058 - _S1059, axis_7);
        var dv_3 : f32 = dot(d_40, axis_7);
        if((abs(dv_3)) < 9.99999971718068537e-10f)
        {
            if((abs(o_15)) > (_S1062[ax_3]))
            {
                return 1.00000001504746622e+30f;
            }
            ax_3 = ax_3 + u32(1);
            continue;
        }
        var ta_4 : f32 = (- _S1062[ax_3] - o_15) / dv_3;
        var tb_4 : f32 = (_S1062[ax_3] - o_15) / dv_3;
        var _S1063 : f32 = min(t1_4, max(ta_4, tb_4));
        t0_3 = max(t0_3, min(ta_4, tb_4));
        t1_4 = _S1063;
        ax_3 = ax_3 + u32(1);
    }
    var _S1064 : bool;
    if(!(t0_3 <= t1_4))
    {
        _S1064 = true;
    }
    else
    {
        _S1064 = t1_4 < 0.0f;
    }
    if(_S1064)
    {
        return 1.00000001504746622e+30f;
    }
    return t0_3 - _S1057;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_cover(@builtin(global_invocation_id) id_90 : vec3<u32>)
{
    var k_87 : u32 = id_90.x;
    var _S1065 : bool;
    if(k_87 >= (params_0.chunk_count_0))
    {
        _S1065 = true;
    }
    else
    {
        _S1065 = (params_0.shot_count_0) == u32(0);
    }
    if(_S1065)
    {
        _S1065 = true;
    }
    else
    {
        _S1065 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1065)
    {
        return;
    }
    var b_97 : u32;
    var p1_1 : vec4<f32>;
    var p2_3 : vec4<f32>;
    var _S1066 : bool = cover_patch_0(k_87, &(b_97), &(p1_1), &(p2_3));
    if(!_S1066)
    {
        return;
    }
    var _S1067 : u32 = a_cover_0() + u32(128) * b_97;
    var s_49 : u32 = u32(0);
    loop
    {
        if(s_49 < u32(64))
        {
        }
        else
        {
            break;
        }
        var t_23 : f32 = cover_depth_0(k_87, s_49, p1_1.xyz, p2_3.xyz, p2_3.w, p1_1.w);
        if(t_23 < 5.0000000752373311e+29f)
        {
            var _S1068 : u32 = atomicMin(&(atom_0[_S1067 + u32(2) * s_49]), ordered_0(t_23));
        }
        s_49 = s_49 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_claim(@builtin(global_invocation_id) id_91 : vec3<u32>)
{
    var k_88 : u32 = id_91.x;
    var _S1069 : bool;
    if(k_88 >= (params_0.chunk_count_0))
    {
        _S1069 = true;
    }
    else
    {
        _S1069 = (params_0.shot_count_0) == u32(0);
    }
    if(_S1069)
    {
        _S1069 = true;
    }
    else
    {
        _S1069 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1069)
    {
        return;
    }
    var b_98 : u32;
    var p1_2 : vec4<f32>;
    var p2_4 : vec4<f32>;
    var _S1070 : bool = cover_patch_0(k_88, &(b_98), &(p1_2), &(p2_4));
    if(!_S1070)
    {
        return;
    }
    var _S1071 : u32 = a_cover_0() + u32(128) * b_98;
    var s_50 : u32 = u32(0);
    loop
    {
        if(s_50 < u32(64))
        {
        }
        else
        {
            break;
        }
        var _S1072 : u32 = _S1071 + u32(2) * s_50;
        var first_4 : u32 = atomicLoad(&(atom_0[_S1072]));
        if(first_4 == u32(4294967295))
        {
            s_50 = s_50 + u32(1);
            continue;
        }
        var t_24 : f32 = cover_depth_0(k_88, s_50, p1_2.xyz, p2_4.xyz, p2_4.w, p1_2.w);
        if(t_24 < 5.0000000752373311e+29f)
        {
            _S1069 = t_24 <= (unordered_0(first_4) + 0.00009999999747379f);
        }
        else
        {
            _S1069 = false;
        }
        if(_S1069)
        {
            var _S1073 : u32 = atomicMin(&(atom_0[_S1072 + u32(1)]), k_88);
        }
        s_50 = s_50 + u32(1);
    }
    return;
}

fn same_body_0( j_22 : u32,  k_89 : u32) -> bool
{
    return (bitcast<u32>((shots_0[u32(5) * j_22].x))) == (bitcast<u32>((shots_0[u32(5) * k_89].x)));
}

fn lead_of_0( k_90 : u32) -> u32
{
    var j_23 : u32 = u32(0);
    loop
    {
        if(j_23 < k_90)
        {
        }
        else
        {
            break;
        }
        if(same_body_0(j_23, k_90))
        {
            return j_23;
        }
        j_23 = j_23 + u32(1);
    }
    return k_90;
}

fn lead_shot_0( k_91 : u32) -> bool
{
    return (lead_of_0(k_91)) == k_91;
}

fn strike_load_0( k_92 : u32,  slot_26 : u32,  f_21 : vec3<f32>,  at_32 : vec3<f32>,  tau_10 : f32,  budget_0 : f32) -> f32
{
    var _S1074 : bool;
    if(!crushable_0(k_92))
    {
        _S1074 = true;
    }
    else
    {
        _S1074 = (((crush_flags_0(k_92)) & (u32(1)))) != u32(0);
    }
    if(_S1074)
    {
        _S1074 = true;
    }
    else
    {
        _S1074 = !(budget_0 > 0.0f);
    }
    if(_S1074)
    {
        return 0.0f;
    }
    var q_46 : Quat_0;
    var origin_21 : vec3<f32>;
    structure_pose_2(slot_26, u32(7) * slot_26, &(q_46), &(origin_21));
    var centre_5 : vec3<f32> = origin_21 + rotate_0(q_46, chunks_0[u32(4) * k_92].xyz);
    var bonds_4 : vec4<f32> = bond_centroid_0(k_92, q_46, origin_21, centre_5);
    if(!((bonds_4.w) > 0.0f))
    {
        return 0.0f;
    }
    var w_17 : Sym_0 = sym_add_0(sym_outer_0(at_32 - centre_5, f_21), sym_outer_0(bonds_4.xyz, (vec3<f32>(0) - f_21)));
    var before_0 : f32 = crush_rw_0[k_92].x;
    var step_9 : vec4<f32> = crush_two_0(w_17, min(tau_10, params_0.dt_0), w_17, 0.0f, k_92, before_0);
    var _S1075 : u32 = u32(2) * k_92;
    var per_0 : f32 = crush_tab_0[_S1075].w * crush_tab_0[_S1075 + u32(1)].y;
    var energy_2 : f32 = (step_9.x - before_0) * per_0;
    var energy_3 : f32;
    var step_10 : vec4<f32>;
    if(energy_2 > budget_0)
    {
        var d_41 : f32 = before_0 + budget_0 / per_0;
        var _S1076 : f32 = min(d_41, 1.0f);
        var _S1077 : f32 = step_9.y;
        var _S1078 : f32 = step_9.z;
        if(d_41 >= 1.0f)
        {
            energy_3 = 1.0f;
        }
        else
        {
            energy_3 = 0.0f;
        }
        step_10 = vec4<f32>(_S1076, _S1077, _S1078, energy_3);
        energy_3 = budget_0;
    }
    else
    {
        step_10 = step_9;
        energy_3 = energy_2;
    }
    crush_record_0(k_92, step_10, u32(2));
    return energy_3;
}

fn cell_in_0( mask_0 : vec2<u32>,  c_38 : u32) -> bool
{
    return (((((mask_0[c_38 / u32(32)]) >> ((c_38 % u32(32))))) & (u32(1)))) != u32(0);
}

fn strike_crush_body_0( b_99 : u32,  s_51 : u32,  budget_1 : f32) -> f32
{
    var total_1 : u32;
    var _S1079 : bool;
    var bill_2 : u32 = crush_0.r_bill_0 + u32(4) * b_99;
    var _S1080 : u32 = bill_2 + u32(1);
    var p3_1 : vec4<f32> = crush_rw_0[bill_2 + u32(3)];
    var contact_33 : vec3<f32> = crush_rw_0[_S1080].xyz;
    var d_42 : vec3<f32> = crush_rw_0[bill_2 + u32(2)].xyz;
    var _S1081 : f32 = crush_rw_0[bill_2 + u32(2)].w;
    var _S1082 : f32 = crush_rw_0[_S1080].w;
    var _S1083 : u32 = a_cover_0() + u32(128) * b_99;
    var first_5 : f32 = 1.00000001504746622e+30f;
    var c_39 : u32 = u32(0);
    loop
    {
        if(c_39 < u32(64))
        {
        }
        else
        {
            break;
        }
        var _S1084 : u32 = _S1083 + u32(2) * c_39;
        var _S1085 : u32 = atomicLoad(&(atom_0[_S1084 + u32(1)]));
        if(_S1085 == u32(4294967295))
        {
            c_39 = c_39 + u32(1);
            continue;
        }
        var rho_3 : f32;
        var _S1086 : vec3<f32> = cover_offset_1(c_39, d_42, _S1081, &(rho_3));
        var _S1087 : u32 = atomicLoad(&(atom_0[_S1084]));
        first_5 = min(first_5, unordered_0(_S1087) + _S1082 - sqrt(max(_S1082 * _S1082 - rho_3 * rho_3, 0.0f)));
        c_39 = c_39 + u32(1);
    }
    var counted_0 : vec2<u32> = vec2<u32>(u32(0));
    c_39 = u32(0);
    var total_2 : u32 = u32(0);
    loop
    {
        if(c_39 < u32(64))
        {
        }
        else
        {
            break;
        }
        var _S1088 : u32 = _S1083 + u32(2) * c_39;
        var _S1089 : u32 = atomicLoad(&(atom_0[_S1088 + u32(1)]));
        if(_S1089 == u32(4294967295))
        {
            c_39 = c_39 + u32(1);
            continue;
        }
        var rho_4 : f32;
        var _S1090 : vec3<f32> = cover_offset_1(c_39, d_42, _S1081, &(rho_4));
        var _S1091 : u32 = atomicLoad(&(atom_0[_S1088]));
        if((unordered_0(_S1091) + _S1082 - sqrt(max(_S1082 * _S1082 - rho_4 * rho_4, 0.0f)) - first_5) <= (p3_1.z))
        {
            counted_0[c_39 / u32(32)] = ((counted_0[c_39 / u32(32)]) | (((u32(1) << ((c_39 % u32(32)))))));
            total_1 = total_2 + u32(1);
        }
        else
        {
            total_1 = total_2;
        }
        total_2 = total_1;
        c_39 = c_39 + u32(1);
    }
    var _S1092 : vec3<f32> = vec3<f32>(0.0f);
    var energy_4 : f32;
    var point_1 : vec3<f32>;
    if(total_2 == u32(0))
    {
        var energy_5 : f32 = strike_load_0(u32(p3_1.w) - u32(1), b_99, d_42 * vec3<f32>(p3_1.x), contact_33, p3_1.y, budget_1);
        var _S1093 : vec3<f32> = vec3<f32>(energy_5) * contact_33;
        energy_4 = energy_5;
        point_1 = _S1093;
    }
    else
    {
        energy_4 = 0.0f;
        point_1 = _S1092;
    }
    c_39 = u32(0);
    loop
    {
        if(c_39 < u32(64))
        {
        }
        else
        {
            break;
        }
        if(!cell_in_0(counted_0, c_39))
        {
            c_39 = c_39 + u32(1);
            continue;
        }
        var k_93 : u32 = atomicLoad(&(atom_0[_S1083 + u32(2) * c_39 + u32(1)]));
        var seen_0 : bool = false;
        total_1 = u32(0);
        loop
        {
            if(total_1 < c_39)
            {
            }
            else
            {
                break;
            }
            if(seen_0)
            {
                seen_0 = true;
            }
            else
            {
                if(cell_in_0(counted_0, total_1))
                {
                    var _S1094 : u32 = atomicLoad(&(atom_0[_S1083 + u32(2) * total_1 + u32(1)]));
                    _S1079 = _S1094 == k_93;
                }
                else
                {
                    _S1079 = false;
                }
                seen_0 = _S1079;
            }
            total_1 = total_1 + u32(1);
        }
        if(seen_0)
        {
            c_39 = c_39 + u32(1);
            continue;
        }
        var e_16 : u32 = c_39;
        var at_33 : vec3<f32> = _S1092;
        var n_10 : u32 = u32(0);
        loop
        {
            if(e_16 < u32(64))
            {
            }
            else
            {
                break;
            }
            if(!cell_in_0(counted_0, e_16))
            {
                _S1079 = true;
            }
            else
            {
                var _S1095 : u32 = atomicLoad(&(atom_0[_S1083 + u32(2) * e_16 + u32(1)]));
                _S1079 = _S1095 != k_93;
            }
            if(_S1079)
            {
                e_16 = e_16 + u32(1);
                continue;
            }
            var rho_5 : f32;
            var _S1096 : vec3<f32> = contact_33 + cover_offset_1(e_16, d_42, _S1081, &(rho_5));
            var _S1097 : u32 = atomicLoad(&(atom_0[_S1083 + u32(2) * e_16]));
            var _S1098 : u32 = n_10 + u32(1);
            at_33 = at_33 + (_S1096 + d_42 * vec3<f32>(unordered_0(_S1097)));
            n_10 = _S1098;
            e_16 = e_16 + u32(1);
        }
        var _S1099 : f32 = f32(n_10);
        var at_34 : vec3<f32> = at_33 / vec3<f32>(_S1099);
        var took_0 : f32 = strike_load_0(k_93, b_99, d_42 * vec3<f32>((p3_1.x * _S1099 / f32(total_2))), at_34, p3_1.y, budget_1 - energy_4);
        var point_2 : vec3<f32> = point_1 + vec3<f32>(took_0) * at_34;
        energy_4 = energy_4 + took_0;
        point_1 = point_2;
        c_39 = c_39 + u32(1);
    }
    crush_rw_0[bill_2] = vec4<f32>(energy_4, f32(s_51 + u32(1)), 0.0f, 0.0f);
    if(energy_4 > 0.0f)
    {
        crush_rw_0[_S1080] = vec4<f32>(point_1 / vec3<f32>(energy_4), 0.0f);
    }
    return energy_4;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_crush(@builtin(global_invocation_id) id_92 : vec3<u32>)
{
    var s_52 : u32 = id_92.x;
    var _S1100 : bool;
    if(s_52 >= (params_0.shot_count_0))
    {
        _S1100 = true;
    }
    else
    {
        _S1100 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1100)
    {
        _S1100 = true;
    }
    else
    {
        _S1100 = !lead_shot_0(s_52);
    }
    if(_S1100)
    {
        return;
    }
    var sb_6 : u32 = u32(7) * (bitcast<u32>((shots_0[u32(5) * s_52].x)));
    var inv_mass_12 : f32 = bodies_0[sb_6].w;
    var v_22 : vec3<f32> = bodies_0[sb_6 + u32(3)].xyz;
    var budget_2 : f32;
    if(inv_mass_12 > 0.0f)
    {
        budget_2 = 0.5f * dot(v_22, v_22) / inv_mass_12;
    }
    else
    {
        budget_2 = 1.00000001504746622e+30f;
    }
    var b_100 : u32 = u32(0);
    loop
    {
        if(b_100 < (params_0.body_count_0))
        {
        }
        else
        {
            break;
        }
        var shot_14 : u32;
        var _S1101 : bool = struck_2(b_100, &(shot_14));
        if(!_S1101)
        {
            _S1100 = true;
        }
        else
        {
            _S1100 = !same_body_0(shot_14, s_52);
        }
        var _S1102 : bool;
        if(_S1100)
        {
            _S1102 = true;
        }
        else
        {
            _S1102 = (crush_rw_0[crush_0.r_bill_0 + u32(4) * b_100 + u32(3)].w) == 0.0f;
        }
        if(_S1102)
        {
            b_100 = b_100 + u32(1);
            continue;
        }
        var _S1103 : f32 = strike_crush_body_0(b_100, shot_14, budget_2);
        budget_2 = budget_2 - _S1103;
        b_100 = b_100 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_bill(@builtin(global_invocation_id) id_93 : vec3<u32>)
{
    var s_53 : u32 = id_93.x;
    var _S1104 : bool;
    if(s_53 >= (params_0.shot_count_0))
    {
        _S1104 = true;
    }
    else
    {
        _S1104 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1104)
    {
        return;
    }
    crush_rw_0[crush_0.r_shot_0 + s_53] = vec4<f32>(0.0f);
    if(!lead_shot_0(s_53))
    {
        return;
    }
    var b_101 : u32 = u32(0);
    var energy_6 : f32 = 0.0f;
    loop
    {
        if(b_101 < (params_0.body_count_0))
        {
        }
        else
        {
            break;
        }
        var bill_3 : vec4<f32> = crush_rw_0[crush_0.r_bill_0 + u32(4) * b_101];
        var _S1105 : f32 = crush_rw_0[crush_0.r_bill_0 + u32(4) * b_101].y;
        if(_S1105 > 0.0f)
        {
            _S1104 = same_body_0(u32(_S1105) - u32(1), s_53);
        }
        else
        {
            _S1104 = false;
        }
        if(_S1104)
        {
            energy_6 = energy_6 + bill_3.x;
        }
        b_101 = b_101 + u32(1);
    }
    if(!(energy_6 > 0.0f))
    {
        return;
    }
    var sb_7 : u32 = u32(7) * (bitcast<u32>((shots_0[u32(5) * s_53].x)));
    var inv_mass_13 : f32 = bodies_0[sb_7].w;
    if(!(inv_mass_13 > 0.0f))
    {
        return;
    }
    var m_11 : f32 = 1.0f / inv_mass_13;
    var v_23 : vec3<f32> = bodies_0[sb_7 + u32(3)].xyz;
    var speed_18 : f32 = length(v_23);
    var j_24 : f32 = m_11 * (speed_18 - sqrt(max(speed_18 * speed_18 - 2.0f * energy_6 / m_11, 0.0f)));
    var _S1106 : bool = speed_18 > 0.0f;
    var _S1107 : vec3<f32>;
    if(_S1106)
    {
        _S1107 = (vec3<f32>(0) - v_23) * vec3<f32>((j_24 / (m_11 * speed_18)));
    }
    else
    {
        _S1107 = vec3<f32>(0.0f);
    }
    var region_8 : u32 = u32(0);
    loop
    {
        if(region_8 < u32(2))
        {
        }
        else
        {
            break;
        }
        var w_18 : u32 = sb_7 + region_8 * u32(7) * params_0.max_bodies_0 + u32(3);
        bodies_0[w_18] = vec4<f32>(bodies_0[w_18].xyz + _S1107, bodies_0[w_18].w);
        region_8 = region_8 + u32(1);
    }
    if(_S1106)
    {
        _S1107 = v_23 * vec3<f32>((j_24 / speed_18));
    }
    else
    {
        _S1107 = vec3<f32>(0.0f);
    }
    crush_rw_0[crush_0.r_shot_0 + s_53] = vec4<f32>(_S1107, energy_6);
    return;
}

fn inverse_rotate_0( q_47 : Quat_0,  v_24 : vec3<f32>) -> vec3<f32>
{
    var c_40 : Quat_0;
    c_40.w_0 = q_47.w_0;
    c_40.x_0 = - q_47.x_0;
    c_40.y_0 = - q_47.y_0;
    c_40.z_0 = - q_47.z_0;
    return rotate_0(c_40, v_24);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_push(@builtin(global_invocation_id) id_94 : vec3<u32>)
{
    var b_102 : u32 = id_94.x;
    var _S1108 : bool;
    if(b_102 >= (params_0.body_count_0))
    {
        _S1108 = true;
    }
    else
    {
        _S1108 = (params_0.shot_count_0) == u32(0);
    }
    if(_S1108)
    {
        _S1108 = true;
    }
    else
    {
        _S1108 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1108)
    {
        return;
    }
    var _S1109 : u32 = u32(4) * b_102;
    var bill_4 : vec4<f32> = crush_rw_0[crush_0.r_bill_0 + _S1109];
    var _S1110 : f32 = crush_rw_0[crush_0.r_bill_0 + _S1109].x;
    if(!(_S1110 > 0.0f))
    {
        return;
    }
    var paid_0 : vec4<f32> = crush_rw_0[crush_0.r_shot_0 + lead_of_0(u32(bill_4.y) - u32(1))];
    var bw_0 : u32 = u32(7) * b_102;
    var inv_mass_14 : f32 = bodies_0[bw_0].w;
    var _S1111 : f32 = crush_rw_0[crush_0.r_shot_0 + lead_of_0(u32(bill_4.y) - u32(1))].w;
    if(!(_S1111 > 0.0f))
    {
        _S1108 = true;
    }
    else
    {
        _S1108 = inv_mass_14 == 0.0f;
    }
    if(_S1108)
    {
        return;
    }
    var j_25 : vec3<f32> = paid_0.xyz * vec3<f32>((_S1110 / _S1111));
    var o_16 : Quat_0 = quat_of_0(bodies_0[bw_0 + u32(1)]);
    var _S1112 : vec3<f32> = rotate_0(o_16, bodies_0[bw_0 + u32(2)].xyz * inverse_rotate_0(o_16, cross(to_rubble_0(crush_rw_0[crush_0.r_bill_0 + _S1109 + u32(1)].xyz) - bodies_0[bw_0].xyz, j_25)));
    var region_9 : u32 = u32(0);
    loop
    {
        if(region_9 < u32(2))
        {
        }
        else
        {
            break;
        }
        var w_19 : u32 = bw_0 + region_9 * u32(7) * params_0.max_bodies_0;
        var _S1113 : u32 = w_19 + u32(3);
        bodies_0[_S1113] = vec4<f32>(bodies_0[_S1113].xyz + j_25 * vec3<f32>(inv_mass_14), bodies_0[_S1113].w);
        var _S1114 : u32 = w_19 + u32(4);
        bodies_0[_S1114] = vec4<f32>(bodies_0[_S1114].xyz + _S1112, bodies_0[_S1114].w);
        region_9 = region_9 + u32(1);
    }
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_crush_bonds_gate(@builtin(global_invocation_id) id_95 : vec3<u32>)
{
    var run_2 : bool;
    if((crush_0.enabled_0) != u32(0))
    {
        var _S1115 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(24)]));
        run_2 = _S1115 != u32(0);
    }
    else
    {
        run_2 = false;
    }
    atomicStore(&(atom_0[a_counters_0() + u32(24)]), u32(0));
    var _S1116 : u32;
    if(run_2)
    {
        var _S1117 : u32 = groups_of_0(params_0.bond_count_0, u32(64));
        _S1116 = _S1117;
    }
    else
    {
        _S1116 = u32(0);
    }
    set_args_0(u32(32), _S1116);
    if(run_2)
    {
        var _S1118 : u32 = groups_of_0(params_0.chunk_count_0, u32(64));
        _S1116 = _S1118;
    }
    else
    {
        _S1116 = u32(0);
    }
    set_args_0(u32(33), _S1116);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_bonds(@builtin(global_invocation_id) id_96 : vec3<u32>)
{
    var i_38 : u32 = id_96.x;
    var _S1119 : bool;
    if(i_38 >= (params_0.bond_count_0))
    {
        _S1119 = true;
    }
    else
    {
        _S1119 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1119)
    {
        _S1119 = true;
    }
    else
    {
        _S1119 = work_0[w_alive_0() + i_38] == u32(0);
    }
    if(_S1119)
    {
        return;
    }
    var bond_18 : vec4<u32> = bonds_0[i_38];
    var _S1120 : u32 = bond_18.x;
    if((((((bitcast<u32>((crush_rw_0[_S1120].w))) | ((bitcast<u32>((crush_rw_0[bond_18.y].w)))))) & (u32(2)))) == u32(0))
    {
        return;
    }
    work_0[w_alive_0() + i_38] = u32(0);
    var _S1121 : u32 = atomicOr(&(atom_0[a_dirty_0() + body_of_0(_S1120)]), u32(1));
    var _S1122 : u32 = a_counters_0();
    var _S1123 : u32 = atomicAdd(&(atom_0[_S1122]), u32(1));
    var _S1124 : u32 = atomicAdd(&(atom_0[_S1122 + u32(1)]), u32(1));
    event_broken_0(i_38);
    return;
}

fn crush_pieces_0( k_94 : u32) -> u32
{
    if((crush_0.mode_1) == u32(1))
    {
        return crush_0.fragments_0;
    }
    if((crush_0.mode_1) == u32(2))
    {
        return u32(crush_tab_0[u32(2) * k_94 + u32(1)].w + 0.5f);
    }
    return u32(0);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_mark(@builtin(global_invocation_id) id_97 : vec3<u32>)
{
    var c_41 : u32 = id_97.x;
    var _S1125 : bool;
    if(c_41 >= (params_0.chunk_count_0))
    {
        _S1125 = true;
    }
    else
    {
        _S1125 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1125)
    {
        return;
    }
    var now_0 : u32;
    if((((crush_flags_0(c_41)) & (u32(2)))) != u32(0))
    {
        now_0 = u32(1);
    }
    else
    {
        now_0 = u32(0);
    }
    var _S1126 : bool = now_0 != u32(0);
    if(_S1126)
    {
        now_0 = (u32(1048576) | ((crush_pieces_0(c_41))));
    }
    else
    {
        now_0 = u32(0);
    }
    work_0[w_new_0() + c_41] = now_0;
    if(_S1126)
    {
        var _S1127 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(10)]), u32(1));
    }
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_crush_gate(@builtin(global_invocation_id) id_98 : vec3<u32>)
{
    var run_3 : bool;
    if((crush_0.enabled_0) != u32(0))
    {
        var _S1128 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(10)]));
        run_3 = _S1128 != u32(0);
    }
    else
    {
        run_3 = false;
    }
    var _S1129 : u32 = a_counters_0();
    atomicStore(&(atom_0[_S1129 + u32(10)]), u32(0));
    atomicStore(&(atom_0[_S1129 + u32(7)]), u32(0));
    var _S1130 : u32;
    if(run_3)
    {
        var _S1131 : u32 = groups_of_0(params_0.chunk_count_0, u32(64));
        _S1130 = _S1131;
    }
    else
    {
        _S1130 = u32(0);
    }
    set_args_0(u32(14), _S1130);
    if(run_3)
    {
        var _S1132 : u32 = groups_of_0(params_0.chunk_count_0, u32(1024));
        _S1130 = _S1132;
    }
    else
    {
        _S1130 = u32(0);
    }
    set_args_0(u32(15), _S1130);
    var _S1133 : i32;
    if(run_3)
    {
        _S1133 = i32(1);
    }
    else
    {
        _S1133 = i32(0);
    }
    set_args_0(u32(16), u32(_S1133));
    return;
}

fn write_body_0( slot_27 : u32,  pos_1 : vec3<f32>,  inv_mass_15 : f32,  orientation_1 : Quat_0,  inv_inertia_1 : vec3<f32>,  flags_3 : u32,  v_25 : vec3<f32>,  w_20 : vec3<f32>)
{
    var region_10 : u32 = u32(0);
    loop
    {
        if(region_10 < u32(2))
        {
        }
        else
        {
            break;
        }
        var b_103 : u32 = u32(7) * (slot_27 + region_10 * params_0.max_bodies_0);
        bodies_0[b_103] = vec4<f32>(pos_1, inv_mass_15);
        bodies_0[b_103 + u32(1)] = quat_vec_0(orientation_1);
        bodies_0[b_103 + u32(2)] = vec4<f32>(inv_inertia_1, (bitcast<f32>((flags_3))));
        bodies_0[b_103 + u32(3)] = vec4<f32>(v_25, 0.0f);
        bodies_0[b_103 + u32(4)] = vec4<f32>(w_20, (bitcast<f32>((frame_step_0()))));
        bodies_0[b_103 + u32(5)] = vec4<f32>(0.0f);
        bodies_0[b_103 + u32(6)] = vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f);
        region_10 = region_10 + u32(1);
    }
    return;
}

fn crush_particle_spot_0( k_95 : u32,  i_39 : u32) -> vec3<f32>
{
    var h_8 : u32 = ((k_95 * u32(2654435761)) ^ ((i_39 * u32(2246822519))));
    var h_9 : u32 = ((h_8 ^ (((h_8 >> (u32(15))))))) * u32(739982445);
    var h_10 : u32 = ((h_9 ^ (((h_9 >> (u32(12))))))) * u32(695872825);
    var h_11 : u32 = (h_10 ^ (((h_10 >> (u32(15))))));
    return vec3<f32>(f32((h_11 & (u32(1023)))), f32((((h_11 >> (u32(10)))) & (u32(1023)))), f32(((h_11 * u32(2654435761) + u32(2135587861)) & (u32(1023))))) / vec3<f32>(511.5f) - vec3<f32>(1.0f);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_apply(@builtin(global_invocation_id) id_99 : vec3<u32>)
{
    var k_96 : u32 = id_99.x;
    var _S1134 : bool;
    if(k_96 >= (params_0.chunk_count_0))
    {
        _S1134 = true;
    }
    else
    {
        _S1134 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1134)
    {
        return;
    }
    var cs_0 : vec4<f32> = crush_rw_0[k_96];
    var flags_4 : u32 = (bitcast<u32>((crush_rw_0[k_96].w)));
    if(((flags_4 & (u32(2)))) == u32(0))
    {
        return;
    }
    crush_rw_0[k_96] = vec4<f32>(cs_0.xyz, (bitcast<f32>(((flags_4 & (u32(4294967293)))))));
    var slot_28 : u32 = body_of_0(k_96);
    var bw_1 : u32 = u32(7) * slot_28;
    var b0_2 : vec4<f32> = bodies_0[bw_1];
    var orientation_2 : Quat_0 = quat_of_0(bodies_0[bw_1 + u32(1)]);
    var v_26 : vec3<f32> = bodies_0[bw_1 + u32(3)].xyz;
    var w_21 : vec3<f32> = bodies_0[bw_1 + u32(4)].xyz;
    var _S1135 : u32 = u32(4) * k_96;
    var mass_2 : f32 = chunks_0[_S1135].w;
    var volume_1 : f32 = crush_tab_0[u32(2) * k_96 + u32(1)].y;
    var scanned_0 : u32 = work_0[w_rank_0() + k_96];
    var rank_0 : u32 = work_0[w_rank_0() + k_96] / u32(1048576);
    var pieces_0 : u32 = crush_pieces_0(k_96);
    if(rank_0 >= (crush_0.max_events_0))
    {
        var _S1136 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(32));
    }
    var _S1137 : vec3<f32> = vec3<f32>(0.0f);
    if((crush_0.mode_1) == u32(1))
    {
        _S1134 = (crush_0.fragments_0) > u32(0);
    }
    else
    {
        _S1134 = false;
    }
    var first_6 : u32;
    var n_11 : u32;
    var i_40 : u32;
    var half_3 : vec3<f32>;
    if(_S1134)
    {
        var _S1138 : u32 = a_counters_0();
        var _S1139 : u32 = atomicLoad(&(atom_0[_S1138 + u32(8)]));
        var base_8 : u32 = _S1139 + ((scanned_0 & (u32(1048575))));
        if((base_8 + crush_0.fragments_0) > (crush_0.pool_size_0))
        {
            var _S1140 : u32 = atomicOr(&(atom_0[_S1138 + u32(3)]), u32(16));
            first_6 = u32(4294967295);
        }
        else
        {
            first_6 = base_8;
        }
        var q_48 : Quat_0;
        var origin_22 : vec3<f32>;
        structure_pose_5(slot_28, bw_1, &(q_48), &(origin_22));
        var _S1141 : vec3<f32> = origin_22 + rotate_0(q_48, chunks_0[_S1135].xyz);
        var _S1142 : u32 = u32(3) * k_96;
        var box_0 : Quat_0 = normalized_0(quat_mul_0(q_48, quat_of_0(geometry_0[_S1142 + u32(2)])));
        var h_12 : vec3<f32> = geometry_0[_S1142 + u32(1)].xyz;
        var g_2 : vec3<u32> = vec3<u32>(vec3<i32>(i32(1)));
        var cell_0 : vec3<f32> = h_12;
        n_11 = crush_0.fragments_0;
        loop
        {
            if(n_11 > u32(1))
            {
            }
            else
            {
                break;
            }
            if((cell_0.x) >= (cell_0.y))
            {
                _S1134 = (cell_0.x) >= (cell_0.z);
            }
            else
            {
                _S1134 = false;
            }
            if(_S1134)
            {
                i_40 = u32(0);
            }
            else
            {
                if((cell_0.y) >= (cell_0.z))
                {
                    i_40 = u32(1);
                }
                else
                {
                    i_40 = u32(2);
                }
            }
            g_2[i_40] = g_2[i_40] * u32(2);
            cell_0[i_40] = cell_0[i_40] * 0.5f;
            n_11 = (n_11 >> (u32(1)));
        }
        var box_volume_0 : f32 = 8.0f * h_12.x * h_12.y * h_12.z;
        var shrink_0 : f32;
        if(box_volume_0 > 0.0f)
        {
            shrink_0 = min(0.94999998807907104f, pow(volume_1 / box_volume_0, 0.3333333432674408f));
        }
        else
        {
            shrink_0 = 0.94999998807907104f;
        }
        var half_4 : vec3<f32> = cell_0 * vec3<f32>(shrink_0);
        var mf_0 : f32 = mass_2 / f32(crush_0.fragments_0);
        var _S1143 : f32 = half_4.y;
        var _S1144 : f32 = _S1143 * _S1143;
        var _S1145 : f32 = half_4.z;
        var _S1146 : f32 = _S1145 * _S1145;
        var _S1147 : f32 = half_4.x;
        var _S1148 : f32 = _S1147 * _S1147;
        var inertia_2 : vec3<f32> = vec3<f32>((mf_0 / 3.0f)) * vec3<f32>(_S1144 + _S1146, _S1148 + _S1146, _S1148 + _S1144);
        var _S1149 : vec3<f32> = vec3<f32>(1.0f / inertia_2.x, 1.0f / inertia_2.y, 1.0f / inertia_2.z);
        var _S1150 : Quat_0 = rot_to_rubble_0(box_0);
        var _S1151 : f32 = chunks_0[_S1135 + u32(3)].x;
        var _S1152 : f32 = min(_S1147, min(_S1143, _S1145));
        i_40 = u32(0);
        loop
        {
            if(i_40 < (crush_0.fragments_0))
            {
                _S1134 = first_6 != u32(4294967295);
            }
            else
            {
                _S1134 = false;
            }
            if(_S1134)
            {
            }
            else
            {
                break;
            }
            var _S1153 : u32 = i_40 % g_2.x;
            var _S1154 : u32 = i_40 / g_2.x;
            var _S1155 : u32 = _S1154 % g_2.y;
            var _S1156 : u32 = i_40 / (g_2.x * g_2.y);
            var x_12 : vec3<f32> = to_rubble_0(_S1141 + rotate_0(box_0, (vec3<f32>(0) - h_12) + cell_0 * (vec3<f32>(2.0f) * vec3<f32>(vec3<u32>(_S1153, _S1155, _S1156)) + vec3<f32>(1.0f))));
            var entry_11 : vec4<f32> = crush_tab_0[crush_0.t_pool_0 + first_6 + i_40];
            var fs_0 : u32 = (bitcast<u32>((entry_11.x)));
            var fc_3 : u32 = (bitcast<u32>((entry_11.y)));
            write_body_0(fs_0, x_12, 1.0f / mf_0, _S1150, _S1149, u32(9), v_26 + cross(w_21, x_12 - b0_2.xyz), w_21);
            var _S1157 : u32 = u32(4) * fc_3;
            var _S1158 : u32 = _S1157 + u32(1);
            colliders_0[_S1158] = vec4<f32>(0.0f, 0.0f, 0.0f, colliders_0[_S1158].w);
            colliders_0[_S1157 + u32(2)] = vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f);
            colliders_0[_S1157 + u32(3)] = vec4<f32>(half_4, length(half_4));
            var _S1159 : u32 = u32(2) * fc_3;
            collider_info_0[_S1159] = vec4<u32>(u32(4294967295), fs_0, u32(2), collider_info_0[_S1159].w);
            collider_info_0[_S1159 + u32(1)] = vec4<u32>((bitcast<u32>((mf_0))), (bitcast<u32>((_S1151))), (bitcast<u32>((_S1152))), u32(0));
            i_40 = i_40 + u32(1);
        }
        half_3 = half_4;
    }
    else
    {
        first_6 = u32(4294967295);
        half_3 = _S1137;
    }
    if((crush_0.mode_1) == u32(2))
    {
        _S1134 = pieces_0 > u32(0);
    }
    else
    {
        _S1134 = false;
    }
    if(_S1134)
    {
        var _S1160 : u32 = a_counters_0();
        var _S1161 : u32 = atomicLoad(&(atom_0[_S1160 + u32(8)]));
        var base_9 : u32 = _S1161 + ((scanned_0 & (u32(1048575))));
        if((base_9 + pieces_0) > (crush_0.pool_size_0))
        {
            var _S1162 : u32 = atomicOr(&(atom_0[_S1160 + u32(3)]), u32(16));
        }
        else
        {
            first_6 = base_9;
        }
        var q_49 : Quat_0;
        var origin_23 : vec3<f32>;
        structure_pose_5(slot_28, bw_1, &(q_49), &(origin_23));
        var _S1163 : vec3<f32> = origin_23 + rotate_0(q_49, chunks_0[_S1135].xyz);
        var _S1164 : u32 = u32(3) * k_96;
        var _S1165 : Quat_0 = normalized_0(quat_mul_0(q_49, quat_of_0(geometry_0[_S1164 + u32(2)])));
        var h_13 : vec3<f32> = geometry_0[_S1164 + u32(1)].xyz;
        var _S1166 : f32 = f32(pieces_0);
        var _S1167 : f32 = max(pow(0.75f * volume_1 / (3.14159274101257324f * _S1166), 0.3333333432674408f), 0.0020000000949949f);
        var _S1168 : vec3<f32> = vec3<f32>(_S1167, _S1167, _S1167);
        var _S1169 : f32 = mass_2 / _S1166;
        var _S1170 : f32 = chunks_0[_S1135 + u32(3)].x;
        var _S1171 : vec3<f32> = max(h_13 - vec3<f32>(_S1167), vec3<f32>(0.25f) * h_13);
        i_40 = u32(0);
        var mean_4 : vec3<f32> = _S1137;
        loop
        {
            if(i_40 < pieces_0)
            {
            }
            else
            {
                break;
            }
            var mean_5 : vec3<f32> = mean_4 + crush_particle_spot_0(k_96, i_40);
            i_40 = i_40 + u32(1);
            mean_4 = mean_5;
        }
        var mean_6 : vec3<f32> = mean_4 / vec3<f32>(_S1166);
        i_40 = u32(0);
        loop
        {
            if(i_40 < pieces_0)
            {
                _S1134 = first_6 != u32(4294967295);
            }
            else
            {
                _S1134 = false;
            }
            if(_S1134)
            {
            }
            else
            {
                break;
            }
            var x_13 : vec3<f32> = to_rubble_0(_S1163 + rotate_0(_S1165, _S1171 * (crush_particle_spot_0(k_96, i_40) - mean_6)));
            var entry_12 : vec4<f32> = crush_tab_0[crush_0.t_pool_0 + first_6 + i_40];
            var fs_1 : u32 = (bitcast<u32>((entry_12.x)));
            var fc_4 : u32 = (bitcast<u32>((entry_12.y)));
            var _S1172 : f32 = 1.0f / _S1169;
            const _S1173 : vec4<f32> = vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f);
            var _S1174 : Quat_0 = quat_of_0(_S1173);
            if((crush_0.particle_ccd_0) != u32(0))
            {
                n_11 = u32(33024);
            }
            else
            {
                n_11 = u32(0);
            }
            write_body_0(fs_1, x_13, _S1172, _S1174, _S1137, (u32(9) | (n_11)), v_26 + cross(w_21, x_13 - b0_2.xyz), _S1137);
            var _S1175 : u32 = u32(4) * fc_4;
            var _S1176 : u32 = _S1175 + u32(1);
            colliders_0[_S1176] = vec4<f32>(0.0f, 0.0f, 0.0f, colliders_0[_S1176].w);
            colliders_0[_S1175 + u32(2)] = _S1173;
            colliders_0[_S1175 + u32(3)] = vec4<f32>(_S1167, 0.0f, 0.0f, _S1167);
            var _S1177 : u32 = u32(2) * fc_4;
            collider_info_0[_S1177] = vec4<u32>(u32(4294967295), fs_1, u32(2), collider_info_0[_S1177].w);
            collider_info_0[_S1177 + u32(1)] = vec4<u32>((bitcast<u32>((_S1169))), (bitcast<u32>((_S1170))), (bitcast<u32>((_S1167))), u32(0));
            i_40 = i_40 + u32(1);
        }
        half_3 = _S1168;
    }
    if(rank_0 < (crush_0.max_events_0))
    {
        var ev_0 : u32 = crush_0.r_events_0 + u32(6) * rank_0;
        crush_rw_0[ev_0] = vec4<f32>((bitcast<f32>((k_96))), (bitcast<f32>((first_6))), (bitcast<f32>(((flags_4 >> (u32(4)))))), cs_0.x);
        crush_rw_0[ev_0 + u32(1)] = vec4<f32>(b0_2.xyz, mass_2);
        crush_rw_0[ev_0 + u32(2)] = quat_vec_0(orientation_2);
        crush_rw_0[ev_0 + u32(3)] = vec4<f32>(v_26, cs_0.y);
        crush_rw_0[ev_0 + u32(4)] = vec4<f32>(w_21, cs_0.z);
        crush_rw_0[ev_0 + u32(5)] = vec4<f32>(half_3, volume_1);
    }
    write_body_0(slot_28, vec3<f32>(f32(slot_28 % u32(1024)) * crush_0.park_step_0, crush_0.park_y_0, f32(slot_28 / u32(1024)) * crush_0.park_step_0), 0.0f, orientation_2, _S1137, u32(0), _S1137, _S1137);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_crush_end(@builtin(global_invocation_id) id_100 : vec3<u32>)
{
    var total_3 : u32 = work_0[scan_new_blocks_0() + (params_0.chunk_count_0 + u32(1023)) / u32(1024)];
    var events_0 : u32 = work_0[scan_new_blocks_0() + (params_0.chunk_count_0 + u32(1023)) / u32(1024)] / u32(1048576);
    var _S1178 : u32 = a_counters_0();
    atomicStore(&(atom_0[_S1178 + u32(7)]), events_0);
    var _S1179 : u32 = atomicAdd(&(atom_0[_S1178 + u32(9)]), events_0);
    var _S1180 : u32 = atomicAdd(&(atom_0[_S1178 + u32(8)]), (total_3 & (u32(1048575))));
    return;
}

fn h_base_0() -> u32
{
    return a_cover_0() + u32(128) * params_0.body_count_0;
}

fn h_removed_0() -> u32
{
    return h_base_0() + u32(12);
}

fn h_dirty_0() -> u32
{
    return h_removed_0() + params_0.chunk_count_0;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_host_dirty(@builtin(global_invocation_id) id_101 : vec3<u32>)
{
    var i_41 : u32 = id_101.x;
    var _S1181 : u32 = atomicLoad(&(atom_0[h_base_0() + u32(1)]));
    if(i_41 >= _S1181)
    {
        return;
    }
    var c_42 : u32 = atomicLoad(&(atom_0[h_dirty_0() + i_41]));
    if(!live_0(c_42))
    {
        return;
    }
    var _S1182 : u32 = atomicOr(&(atom_0[a_dirty_0() + body_of_0(c_42)]), u32(1));
    var _S1183 : u32 = atomicAdd(&(atom_0[a_counters_0()]), u32(1));
    return;
}

fn h_loads_0() -> u32
{
    return h_dirty_0() + params_0.chunk_count_0;
}

fn h_float_0( at_35 : u32) -> f32
{
    var _S1184 : u32 = atomicLoad(&(atom_0[at_35]));
    return (bitcast<f32>((_S1184)));
}

fn h_load_0( at_36 : u32) -> vec3<f32>
{
    var _S1185 : f32 = h_float_0(at_36);
    var _S1186 : f32 = h_float_0(at_36 + u32(1));
    var _S1187 : f32 = h_float_0(at_36 + u32(2));
    return vec3<f32>(_S1185, _S1186, _S1187);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_host_loads(@builtin(global_invocation_id) id_102 : vec3<u32>)
{
    var k_97 : u32 = id_102.x;
    if(!live_0(k_97))
    {
        return;
    }
    var at_37 : u32 = h_loads_0() + u32(8) * k_97;
    var f_22 : vec3<f32> = h_load_0(at_37);
    var m_12 : vec3<f32> = h_load_0(at_37 + u32(4));
    var _S1188 : vec3<f32> = vec3<f32>(0.0f);
    var _S1189 : bool;
    if((all((f_22 == _S1188))))
    {
        _S1189 = (all((m_12 == _S1188)));
    }
    else
    {
        _S1189 = false;
    }
    if(_S1189)
    {
        return;
    }
    var total_4 : vec3<f32> = loads_0[k_97].yzw + f_22;
    var lp_on_0 : bool = (params_0.load_model_0) == u32(1);
    var lf_1 : vec4<f32>;
    if(lp_on_0)
    {
        lf_1 = loads_0[l_vec_0() + u32(2) * k_97];
    }
    else
    {
        lf_1 = vec4<f32>(0.0f);
    }
    var lm_1 : vec4<f32>;
    if(lp_on_0)
    {
        lm_1 = loads_0[l_vec_0() + u32(2) * k_97 + u32(1)];
    }
    else
    {
        lm_1 = vec4<f32>(0.0f);
    }
    loads_0[k_97] = vec4<f32>(length(total_4), total_4);
    if(lp_on_0)
    {
        var _S1190 : u32 = l_vec_0() + u32(2) * k_97;
        loads_0[_S1190] = vec4<f32>(lf_1.xyz + f_22, lf_1.w);
        loads_0[_S1190 + u32(1)] = vec4<f32>(lm_1.xyz + m_12, lm_1.w);
    }
    return;
}

fn h_sums_0() -> u32
{
    return h_loads_0() + u32(8) * params_0.chunk_count_0;
}

fn h_cut_0() -> u32
{
    return h_sums_0() + u32(12) * params_0.body_count_0;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_host_cut(@builtin(global_invocation_id) id_103 : vec3<u32>)
{
    var i_42 : u32 = id_103.x;
    var _S1191 : u32 = h_base_0();
    var _S1192 : u32 = atomicLoad(&(atom_0[_S1191 + u32(8)]));
    if(i_42 >= _S1192)
    {
        return;
    }
    var b_104 : u32 = atomicLoad(&(atom_0[h_cut_0() + i_42]));
    var _S1193 : bool;
    if(b_104 >= (params_0.bond_count_0))
    {
        _S1193 = true;
    }
    else
    {
        _S1193 = work_0[w_alive_0() + b_104] == u32(0);
    }
    if(_S1193)
    {
        return;
    }
    work_0[w_alive_0() + b_104] = u32(0);
    var _S1194 : u32 = atomicOr(&(atom_0[a_dirty_0() + body_of_0(bonds_0[b_104].x)]), u32(1));
    var _S1195 : u32 = a_counters_0();
    var _S1196 : u32 = atomicAdd(&(atom_0[_S1195]), u32(1));
    var _S1197 : u32 = atomicAdd(&(atom_0[_S1195 + u32(1)]), u32(1));
    event_broken_0(b_104);
    var _S1198 : u32 = atomicAdd(&(atom_0[_S1191 + u32(9)]), u32(1));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_host_park(@builtin(global_invocation_id) id_104 : vec3<u32>)
{
    var i_43 : u32 = id_104.x;
    var _S1199 : u32 = h_base_0();
    var _S1200 : u32 = atomicLoad(&(atom_0[_S1199]));
    if(i_43 >= _S1200)
    {
        return;
    }
    var c_43 : u32 = atomicLoad(&(atom_0[h_removed_0() + i_43]));
    if(!live_0(c_43))
    {
        return;
    }
    var slot_29 : u32 = body_of_0(c_43);
    var orientation_3 : Quat_0 = quat_of_0(bodies_0[u32(7) * slot_29 + u32(1)]);
    var step_11 : f32 = h_float_0(_S1199 + u32(4));
    var _S1201 : f32 = f32(slot_29 % u32(1024)) * step_11;
    var _S1202 : f32 = h_float_0(_S1199 + u32(3));
    var _S1203 : vec3<f32> = vec3<f32>(0.0f);
    write_body_0(slot_29, vec3<f32>(_S1201, _S1202, f32(slot_29 / u32(1024)) * step_11), 0.0f, orientation_3, _S1203, u32(0), _S1203, _S1203);
    var _S1204 : u32 = atomicAdd(&(atom_0[_S1199 + u32(6)]), u32(1));
    return;
}

fn h_add64_0( at_38 : u32,  value_5 : f32,  scale_13 : f32)
{
    var x_14 : f32 = round(value_5 * scale_13);
    if(!((abs(x_14)) < 1.073741824e+09f))
    {
        var _S1205 : u32 = atomicOr(&(atom_0[h_base_0() + u32(7)]), u32(1));
        return;
    }
    var v_27 : i32 = i32(x_14);
    var lo_9 : u32 = (bitcast<u32>((v_27)));
    var old_2 : u32 = atomicAdd(&(atom_0[at_38]), lo_9);
    var carry_2 : u32;
    if((old_2 + lo_9) < old_2)
    {
        carry_2 = u32(1);
    }
    else
    {
        carry_2 = u32(0);
    }
    var _S1206 : u32;
    if(v_27 < i32(0))
    {
        _S1206 = u32(4294967295);
    }
    else
    {
        _S1206 = u32(0);
    }
    var hi_9 : u32 = _S1206 + carry_2;
    if(hi_9 != u32(0))
    {
        var _S1207 : u32 = atomicAdd(&(atom_0[at_38 + u32(1)]), hi_9);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_host_sum(@builtin(global_invocation_id) id_105 : vec3<u32>)
{
    var k_98 : u32 = id_105.x;
    if(!live_0(k_98))
    {
        return;
    }
    var at_39 : u32 = h_loads_0() + u32(8) * k_98;
    var f_23 : vec3<f32> = h_load_0(at_39);
    var m_13 : vec3<f32> = h_load_0(at_39 + u32(4));
    var _S1208 : vec3<f32> = vec3<f32>(0.0f);
    var _S1209 : bool;
    if((all((f_23 == _S1208))))
    {
        _S1209 = (all((m_13 == _S1208)));
    }
    else
    {
        _S1209 = false;
    }
    if(_S1209)
    {
        return;
    }
    var slot_30 : u32 = body_of_0(k_98);
    var b_105 : u32 = u32(7) * slot_30;
    if(!((bodies_0[b_105].w) > 0.0f))
    {
        return;
    }
    var q_50 : Quat_0;
    var origin_24 : vec3<f32>;
    structure_pose_5(slot_30, b_105, &(q_50), &(origin_24));
    var _S1210 : vec3<f32> = cross(origin_24 + rotate_0(q_50, chunks_0[u32(4) * k_98].xyz) - from_rubble_0(bodies_0[b_105].xyz), f_23) + m_13;
    var _S1211 : f32 = h_float_0(h_base_0() + u32(5));
    var _S1212 : u32 = h_sums_0() + u32(12) * slot_30;
    var a_24 : u32 = u32(0);
    loop
    {
        if(a_24 < u32(3))
        {
        }
        else
        {
            break;
        }
        var _S1213 : u32 = u32(2) * a_24;
        h_add64_0(_S1212 + _S1213, f_23[a_24], _S1211);
        h_add64_0(_S1212 + u32(6) + _S1213, _S1210[a_24], _S1211);
        a_24 = a_24 + u32(1);
    }
    return;
}

fn h_read64_0( at_40 : u32,  scale_14 : f32) -> f32
{
    var _S1214 : u32 = atomicLoad(&(atom_0[at_40 + u32(1)]));
    var hi_10 : i32 = (bitcast<i32>((_S1214)));
    var lo_10 : u32 = atomicLoad(&(atom_0[at_40]));
    return (f32(hi_10) * 4.294967296e+09f + f32(lo_10)) / scale_14;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_host_apply(@builtin(global_invocation_id) id_106 : vec3<u32>)
{
    var slot_31 : u32 = id_106.x;
    if(slot_31 >= (params_0.body_count_0))
    {
        return;
    }
    var s_54 : u32 = h_sums_0() + u32(12) * slot_31;
    var scale_15 : f32 = h_float_0(h_base_0() + u32(5));
    var _S1215 : f32 = h_read64_0(s_54, scale_15);
    var _S1216 : f32 = h_read64_0(s_54 + u32(2), scale_15);
    var _S1217 : f32 = h_read64_0(s_54 + u32(4), scale_15);
    var f_24 : vec3<f32> = vec3<f32>(_S1215, _S1216, _S1217);
    var _S1218 : f32 = h_read64_0(s_54 + u32(6), scale_15);
    var _S1219 : f32 = h_read64_0(s_54 + u32(8), scale_15);
    var _S1220 : f32 = h_read64_0(s_54 + u32(10), scale_15);
    var t_25 : vec3<f32> = vec3<f32>(_S1218, _S1219, _S1220);
    var w_22 : u32 = u32(0);
    loop
    {
        if(w_22 < u32(12))
        {
        }
        else
        {
            break;
        }
        atomicStore(&(atom_0[s_54 + w_22]), u32(0));
        w_22 = w_22 + u32(1);
    }
    var _S1221 : vec3<f32> = vec3<f32>(0.0f);
    var _S1222 : bool;
    if((all((f_24 == _S1221))))
    {
        _S1222 = (all((t_25 == _S1221)));
    }
    else
    {
        _S1222 = false;
    }
    if(_S1222)
    {
        return;
    }
    var b_106 : u32 = u32(7) * slot_31;
    var _S1223 : f32 = bodies_0[b_106].w;
    if(!(_S1223 > 0.0f))
    {
        return;
    }
    var q_51 : Quat_0 = quat_of_0(bodies_0[b_106 + u32(1)]);
    var b4_0 : vec4<f32> = bodies_0[b_106 + u32(4)];
    var _S1224 : vec3<f32> = bodies_0[b_106 + u32(3)].xyz + to_rubble_0(f_24) * vec3<f32>((_S1223 * params_0.dt_0));
    var _S1225 : vec3<f32> = bodies_0[b_106 + u32(2)].xyz;
    var _S1226 : vec3<f32> = bodies_0[b_106 + u32(4)].xyz + rotate_0(q_51, _S1225 * inverse_rotate_0(q_51, to_rubble_0(t_25))) * vec3<f32>(params_0.dt_0);
    var _S1227 : u32 = ((((bitcast<u32>((bodies_0[b_106 + u32(2)].w))) & (u32(4294967291)))) | (u32(8)));
    var region_11 : u32 = u32(0);
    loop
    {
        if(region_11 < u32(2))
        {
        }
        else
        {
            break;
        }
        var r_41 : u32 = u32(7) * (slot_31 + region_11 * params_0.max_bodies_0);
        bodies_0[r_41 + u32(2)] = vec4<f32>(_S1225, (bitcast<f32>((_S1227))));
        bodies_0[r_41 + u32(3)] = vec4<f32>(_S1224, 0.0f);
        bodies_0[r_41 + u32(4)] = vec4<f32>(_S1226, b4_0.w);
        region_11 = region_11 + u32(1);
    }
    return;
}

