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
    @align(4) ext_near_0 : u32,
    @align(16) sw_steps_0 : u32,
    @align(4) sw_atom_0 : u32,
    @align(8) sw_pieces_0 : u32,
    @align(4) sw_sides_0 : u32,
    @align(16) sw_colliders_0 : u32,
    @align(4) sw_span_0 : f32,
    @align(8) sw_loose_0 : f32,
    @align(4) sw_h_0 : f32,
    @align(16) sw_groups_0 : u32,
    @align(4) sw_wait_0 : u32,
    @align(8) sw_film_0 : u32,
    @align(4) sw_pad_0 : u32,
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

@binding(29) @group(0) var<storage, read_write> sw_0 : array<vec4<f32>>;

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

@binding(30) @group(0) var<storage, read> engine_scratch_0 : array<u32>;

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
    return a_strike_0() + u32(31) * params_0.body_count_0 + shot_0;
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
    return a_strike_0() + u32(25) * params_0.body_count_0 + u32(6) * b_9;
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

var<private> SW_PART_0 : array<u32, i32(4)> = array<u32, i32(4)>( u32(33952129), u32(17375810), u32(143688740), u32(73418776) );
fn firstbitlow_0( value_0 : u32) -> u32
{
    var _S39 : u32 = firstTrailingBit(value_0);
    return _S39;
}

fn isinf_0( x_1 : f32) -> bool
{
    var _S40 : u32 = (bitcast<u32>((x_1)));
    var _S41 : u32 = (_S40 & (u32(8388607)));
    var _S42 : bool;
    if(((((_S40 >> (u32(23)))) & (u32(255)))) == u32(255))
    {
        _S42 = _S41 == u32(0);
    }
    else
    {
        _S42 = false;
    }
    return _S42;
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
    var _S43 : vec3<f32> = vec3<f32>(0.0f);
    (*p_1) = _S43;
    (*u_1) = _S43;
    (*v_2) = 0.0f;
    (*m_eff_1) = 0.0f;
    var row_0 : u32 = cs_row_0(r_5);
    var ids_1 : vec4<u32> = (bitcast<vec4<u32>>((engine_contacts_0[row_0])));
    if((ids_1.w) == u32(0))
    {
        return false;
    }
    var _S44 : bool = side_0 == u32(0);
    var cm_0 : u32;
    if(_S44)
    {
        cm_0 = ids_1.x;
    }
    else
    {
        cm_0 = ids_1.y;
    }
    var _S45 : u32;
    if(_S44)
    {
        _S45 = ids_1.y;
    }
    else
    {
        _S45 = ids_1.x;
    }
    (*co_0) = _S45;
    var _S46 : u32 = collider_info_0[u32(2) * cm_0].x;
    (*k_5) = _S46;
    var _S47 : bool;
    if(_S46 == u32(4294967295))
    {
        _S47 = true;
    }
    else
    {
        _S47 = (*k_5) >= (params_0.chunk_count_0);
    }
    if(_S47)
    {
        _S47 = true;
    }
    else
    {
        _S47 = (collider_info_0[u32(2) * (*co_0)].z) != u32(2);
    }
    if(_S47)
    {
        return false;
    }
    (*s_2) = body_of_0((*k_5));
    var _S48 : u32 = (bitcast<u32>((colliders_0[u32(4) * (*co_0)].x)));
    (*ob_0) = _S48;
    if(_S48 == (*s_2))
    {
        _S47 = true;
    }
    else
    {
        _S47 = (*ob_0) >= (params_0.max_bodies_0);
    }
    if(_S47)
    {
        return false;
    }
    var launch_1 : u32 = collider_info_0[u32(2) * (*co_0) + u32(1)].w;
    if(launch_1 != u32(0))
    {
        _S47 = work_0[w_marks_0() + (*k_5)] == launch_1;
    }
    else
    {
        _S47 = false;
    }
    if(_S47)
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
    var _S49 : vec3<f32>;
    if(_S44)
    {
        _S49 = (vec3<f32>(0) - n_2);
    }
    else
    {
        _S49 = n_2;
    }
    (*u_1) = _S49;
    var _S50 : Quat_0 = quat_of_0(bodies_0[bs_0 + u32(1)]);
    if(_S44)
    {
        _S49 = engine_contacts_0[row_0 + u32(2)].xyz;
    }
    else
    {
        _S49 = engine_contacts_0[row_0 + u32(3)].xyz;
    }
    var rs_0 : vec3<f32> = rotate_0(_S50, _S49);
    var _S51 : Quat_0 = quat_of_0(bodies_0[bo_0 + u32(1)]);
    if(_S44)
    {
        _S49 = engine_contacts_0[row_0 + u32(3)].xyz;
    }
    else
    {
        _S49 = engine_contacts_0[row_0 + u32(2)].xyz;
    }
    var ro_0 : vec3<f32> = rotate_0(_S51, _S49);
    var _S52 : vec3<f32> = bodies_0[bs_0].xyz + rs_0;
    (*p_1) = _S52;
    var gap_0 : f32 = dot(_S52 - (bodies_0[bo_0].xyz + ro_0), (*u_1));
    (*v_2) = dot(bodies_0[bo_0 + u32(3)].xyz + cross(bodies_0[bo_0 + u32(4)].xyz, ro_0) - (bodies_0[bs_0 + u32(3)].xyz + cross(bodies_0[bs_0 + u32(4)].xyz, rs_0)), (*u_1));
    var window_0 : bool = (params_0.sw_pieces_0) != u32(0);
    if(window_0)
    {
        _S47 = (collider_info_0[u32(2) * (*co_0)].x) >= (params_0.chunk_count_0);
    }
    else
    {
        _S47 = false;
    }
    var slowest_0 : f32;
    if(_S47)
    {
        slowest_0 = min(params_0.strike_speed_0, 9.81000041961669922f * params_0.dt_0);
    }
    else
    {
        slowest_0 = params_0.strike_speed_0;
    }
    if(!((*v_2) > slowest_0))
    {
        return false;
    }
    if(window_0)
    {
        _S47 = gap_0 > ((*v_2) * params_0.dt_0);
    }
    else
    {
        _S47 = false;
    }
    if(_S47)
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

fn add64_0( at_6 : u32,  value_1 : f32,  scale_1 : f32)
{
    var x_2 : f32 = round(value_1 * scale_1);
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

fn group_uniform_0( value_2 : u32,  thread_0 : u32) -> u32
{
    if(thread_0 == u32(0))
    {
        g_group_uniform_0 = value_2;
    }
    var _S152 : u32 = (workgroupUniformLoad(&((g_group_uniform_0))));
    return _S152;
}

fn group_uniform_float_0( value_3 : f32,  thread_1 : u32) -> f32
{
    var _S153 : u32 = group_uniform_0((bitcast<u32>((value_3))), thread_1);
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

fn structure_pose_6( slot_9 : u32,  b_48 : u32,  q_17 : ptr<function, Quat_0>,  origin_9 : ptr<function, vec3<f32>>)
{
    var _S268 : u32 = u32(2) * slot_9;
    var com_6 : vec3<f32> = frames_0[_S268].xyz;
    var _S269 : Quat_0 = normalized_0(quat_mul_0(rot_from_rubble_0(quat_of_0(bodies_0[b_48 + u32(1)])), conj_0(quat_of_0(frames_0[_S268 + u32(1)]))));
    (*q_17) = _S269;
    (*origin_9) = from_rubble_0(bodies_0[b_48].xyz) - rotate_0(_S269, com_6);
    return;
}

fn l_pool_0( half_1 : u32) -> u32
{
    return params_0.chunk_count_0 + u32(3) * params_0.pool_cap_0 * half_1;
}

fn pulse_mean_0( start_0 : f32,  plateau_0 : f32,  plateau_time_0 : f32,  peak_0 : f32,  duration_0 : f32,  dt_1 : f32) -> f32
{
    var _S270 : f32 = start_0 + plateau_time_0;
    var sum_0 : f32 = plateau_0 * max(min(_S270, dt_1) - max(start_0, 0.0f), 0.0f);
    var _S271 : f32 = max(0.0f, _S270);
    var _S272 : f32 = min(dt_1, _S270 + duration_0);
    var _S273 : bool;
    if(_S272 > _S271)
    {
        _S273 = duration_0 > 0.0f;
    }
    else
    {
        _S273 = false;
    }
    var sum_1 : f32;
    if(_S273)
    {
        var w_2 : f32 = 3.14159274101257324f / duration_0;
        sum_1 = sum_0 + peak_0 / w_2 * (cos(w_2 * (_S271 - _S270)) - cos(w_2 * (_S272 - _S270)));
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
    var _S274 : u32 = u32(4) * k_24;
    var _S275 : u32 = w_pulses_0() + _S274;
    var _S276 : u32 = _S275 + u32(2) * from_0;
    var off_0 : u32 = work_0[_S276];
    var carried_0 : u32 = work_0[_S276 + u32(1)];
    var mcount_0 : u32 = sort_0[params_0.chunk_count_0 + u32(1) + k_24];
    var first_0 : bool;
    if(work_0[_S276 + u32(1)] == u32(0))
    {
        first_0 = mcount_0 == u32(0);
    }
    else
    {
        first_0 = false;
    }
    if(first_0)
    {
        var _S277 : u32 = _S275 + u32(2) * to_0;
        work_0[_S277] = u32(0);
        work_0[_S277 + u32(1)] = u32(0);
        var _S278 : vec4<f32> = vec4<f32>(0.0f);
        loads_0[k_24] = _S278;
        if((params_0.load_model_0) == u32(1))
        {
            var _S279 : u32 = l_vec_0() + u32(2) * k_24;
            loads_0[_S279] = _S278;
            loads_0[_S279 + u32(1)] = _S278;
        }
        return;
    }
    var slot_10 : u32 = body_of_0(k_24);
    var b_49 : u32 = u32(7) * slot_10;
    var q_18 : Quat_0;
    var origin_10 : vec3<f32>;
    structure_pose_6(slot_10, b_49, &(q_18), &(origin_10));
    var c0_0 : vec4<f32> = chunks_0[_S274];
    var centre_0 : vec3<f32> = origin_10 + rotate_0(q_18, c0_0.xyz);
    var inv_mass_2 : f32 = bodies_0[b_49].w;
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
        var _S280 : u32 = a_counters_0();
        var base_1 : u32 = atomicAdd(&(atom_0[_S280 + u32(5) + to_0]), room_0);
        if((base_1 + room_0) > (params_0.pool_cap_0))
        {
            var _S281 : u32 = atomicOr(&(atom_0[_S280 + u32(3)]), u32(8));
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
        var _S282 : u32 = base_0;
        base_0 = base_1;
        room_1 = _S282;
    }
    else
    {
        base_0 = u32(0);
        room_1 = room_0;
    }
    var _S283 : u32 = params_0.chunk_count_0;
    var _S284 : f32 = c0_0.w;
    var _S285 : vec4<f32> = chunks_0[_S274 + u32(3)];
    var _S286 : f32 = params_0.band_0;
    var _S287 : f32 = params_0.dt_0;
    var _S288 : bool = (params_0.impact_peak_0) != u32(0);
    var _S289 : u32 = l_pool_0(from_0) + u32(3) * off_0;
    var _S290 : u32 = l_pool_0(to_0) + u32(3) * base_0;
    loop
    {
        var _S291 : vec3<f32> = vec3<f32>(0.0f);
        var _S292 : u32 = sort_0[k_24];
        var _S293 : u32 = sort_0[_S283 + u32(1) + k_24];
        first_0 = true;
        var last_0 : u32 = u32(0);
        var step_3 : u32 = u32(0);
        f_total_0 = _S291;
        t_total_0 = _S291;
        loop
        {
            if(step_3 < _S293)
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
                if(q3_0 < _S293)
                {
                }
                else
                {
                    break;
                }
                var key_1 : u32 = manifolds_0[_S292 + q3_0].ids_0.y + u32(1);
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
            var r_20 : Record_std430_0 = manifolds_0[_S292 + p_12];
            var _S294 : vec3<f32> = r_20.impulse_0.xyz;
            var j_4 : f32 = length(_S294);
            if(j_4 == 0.0f)
            {
                var _S295 : u32 = step_3 + u32(1);
                first_0 = false;
                last_0 = kept_0;
                step_3 = _S295;
                continue;
            }
            var m_other_0 : f32 = r_20.other_0.x;
            if(isinf_0(m_body_0))
            {
                if(isinf_0(m_other_0))
                {
                    m_1 = _S284;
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
            var _S296 : f32 = min(j_4, 2.0f * m_1 * max(r_20.impulse_0.w - _S286, 0.0f));
            if(_S296 < j_4)
            {
                var f_1 : vec3<f32> = _S294 / vec3<f32>(j_4) * vec3<f32>(((j_4 - _S296) / _S287));
                var _S297 : vec3<f32> = t_total_0 + cross(r_20.point_0.xyz - centre_0, f_1);
                f_total_1 = f_total_0 + f_1;
                t_total_1 = _S297;
            }
            else
            {
                f_total_1 = f_total_0;
                t_total_1 = t_total_0;
            }
            f_total_0 = f_total_1;
            t_total_0 = t_total_1;
            var _S295 : u32 = step_3 + u32(1);
            first_0 = false;
            last_0 = kept_0;
            step_3 = _S295;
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
            var _S298 : u32 = _S289 + u32(3) * p_12;
            var a_7 : vec4<f32> = loads_0[_S298];
            var b_50 : vec4<f32> = loads_0[_S298 + u32(1)];
            var c_7 : vec4<f32> = loads_0[_S298 + u32(2)];
            var _S299 : f32 = loads_0[_S298 + u32(1)].w;
            var mean_0 : f32 = pulse_mean_0(loads_0[_S298].x, loads_0[_S298].y, loads_0[_S298].z, loads_0[_S298].w, _S299, _S287);
            if(mean_0 != 0.0f)
            {
                var f_2 : vec3<f32> = c_7.xyz * vec3<f32>(mean_0);
                var _S300 : vec3<f32> = t_total_0 + cross(b_50.xyz - centre_0, f_2);
                f_total_0 = f_total_0 + f_2;
                t_total_0 = _S300;
            }
            if((a_7.x + a_7.z + _S299) > _S287)
            {
                a_7[i32(0)] = a_7[i32(0)] - _S287;
                var _S301 : u32 = _S290 + u32(3) * kept_0;
                loads_0[_S301] = a_7;
                loads_0[_S301 + u32(1)] = b_50;
                loads_0[_S301 + u32(2)] = c_7;
                kept_0 = kept_0 + u32(1);
            }
            p_12 = p_12 + u32(1);
        }
        q3_0 = u32(0);
        overflow_0 = false;
        loop
        {
            if(q3_0 < _S293)
            {
            }
            else
            {
                break;
            }
            var r_21 : Record_std430_0 = manifolds_0[_S292 + q3_0];
            var _S302 : vec3<f32> = r_21.impulse_0.xyz;
            var j_5 : f32 = length(_S302);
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
                    m_1 = _S284;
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
            var _S303 : f32 = r_21.impulse_0.w;
            var _S304 : f32 = min(j_5, 2.0f * m_1 * max(_S303 - _S286, 0.0f));
            if(_S304 <= 0.0f)
            {
                overflow_1 = overflow_0;
                q3_0 = q3_0 + u32(1);
                overflow_0 = overflow_1;
                continue;
            }
            var _S305 : f32 = _S285.y;
            var duration_1 : f32 = hertz_duration_0(m_1, min(r_21.other_0.z, _S285.z), 1.0f / ((1.0f - _S305 * _S305) / _S285.x + 1.0f / r_21.other_0.y), _S303);
            var peak_1 : f32 = 3.14159274101257324f * _S304 / (2.0f * duration_1);
            var dir_0 : vec3<f32> = _S302 / vec3<f32>(j_5);
            var mean_1 : f32;
            if(_S288)
            {
                mean_1 = peak_1;
            }
            else
            {
                mean_1 = pulse_mean_0(0.0f, 0.0f, 0.0f, peak_1, duration_1, _S287);
            }
            if(mean_1 != 0.0f)
            {
                var f_3 : vec3<f32> = dir_0 * vec3<f32>(mean_1);
                var _S306 : vec3<f32> = t_total_0 + cross(r_21.point_0.xyz - centre_0, f_3);
                f_total_1 = f_total_0 + f_3;
                t_total_1 = _S306;
            }
            else
            {
                f_total_1 = f_total_0;
                t_total_1 = t_total_0;
            }
            var kept_1 : u32;
            if(duration_1 > _S287)
            {
                if(kept_0 < room_1)
                {
                    var _S307 : u32 = _S290 + u32(3) * kept_0;
                    loads_0[_S307] = vec4<f32>(- _S287, 0.0f, 0.0f, peak_1);
                    loads_0[_S307 + u32(1)] = vec4<f32>(r_21.point_0.xyz, duration_1);
                    loads_0[_S307 + u32(2)] = vec4<f32>(dir_0, 0.0f);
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
        var _S308 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(8));
    }
    var _S309 : u32 = _S275 + u32(2) * to_0;
    work_0[_S309] = base_0;
    work_0[_S309 + u32(1)] = kept_0;
    loads_0[k_24] = vec4<f32>(length(f_total_0), f_total_0);
    if((params_0.load_model_0) == u32(1))
    {
        var _S310 : u32 = l_vec_0() + u32(2) * k_24;
        loads_0[_S310] = vec4<f32>(f_total_0, 0.0f);
        loads_0[_S310 + u32(1)] = vec4<f32>(t_total_0, 0.0f);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_breaks(@builtin(global_invocation_id) id_6 : vec3<u32>)
{
    var i_7 : u32 = id_6.x;
    var _S311 : bool;
    if(i_7 >= (params_0.bond_used_0))
    {
        _S311 = true;
    }
    else
    {
        _S311 = work_0[w_alive_0() + i_7] == u32(0);
    }
    if(_S311)
    {
        return;
    }
    var bond_3 : vec4<u32> = bonds_0[i_7];
    var _S312 : u32 = bond_3.x;
    if((max(loads_0[_S312].x, loads_0[bond_3.y].x)) > (bitcast<f32>((bond_3.z))))
    {
        work_0[w_alive_0() + i_7] = u32(0);
        var _S313 : u32 = atomicOr(&(atom_0[a_dirty_0() + body_of_0(_S312)]), u32(1));
        var _S314 : u32 = a_counters_0();
        var _S315 : u32 = atomicAdd(&(atom_0[_S314]), u32(1));
        var _S316 : u32 = atomicAdd(&(atom_0[_S314 + u32(1)]), u32(1));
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
    var _S317 : u32 = id_7.x;
    if(_S317 < (params_0.chunk_count_0))
    {
        atomicStore(&(atom_0[a_view_0() + _S317]), u32(0));
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_stress_breaks(@builtin(global_invocation_id) id_8 : vec3<u32>)
{
    var i_8 : u32 = id_8.x;
    var _S318 : bool;
    if(i_8 >= (params_0.bond_used_0))
    {
        _S318 = true;
    }
    else
    {
        _S318 = work_0[w_alive_0() + i_8] == u32(0);
    }
    if(_S318)
    {
        return;
    }
    var bond_4 : vec4<u32> = bonds_0[i_8];
    var capacity_0 : f32 = (bitcast<f32>((bond_4.z)));
    if(capacity_0 <= 0.0f)
    {
        return;
    }
    var _S319 : u32 = bond_4.x;
    var _S320 : u32 = bond_4.y;
    var u_6 : u32 = (bitcast<u32>((max(max(loads_0[_S319].x, loads_0[_S320].x), 0.0f) / capacity_0)));
    var _S321 : u32 = a_view_0();
    var _S322 : u32 = atomicMax(&(atom_0[_S321 + _S319]), u_6);
    var _S323 : u32 = atomicMax(&(atom_0[_S321 + _S320]), u_6);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_host_breaks(@builtin(global_invocation_id) id_9 : vec3<u32>)
{
    var i_9 : u32 = id_9.x;
    var _S324 : u32 = w_host_breaks_0();
    if(i_9 >= work_0[_S324])
    {
        return;
    }
    var b_51 : u32 = work_0[_S324 + u32(1) + i_9];
    var _S325 : bool;
    if(work_0[_S324 + u32(1) + i_9] >= (params_0.bond_count_0))
    {
        _S325 = true;
    }
    else
    {
        _S325 = work_0[w_alive_0() + b_51] == u32(0);
    }
    if(_S325)
    {
        return;
    }
    work_0[w_alive_0() + b_51] = u32(0);
    var _S326 : u32 = atomicOr(&(atom_0[a_dirty_0() + body_of_0(bonds_0[b_51].x)]), u32(1));
    var _S327 : u32 = a_counters_0();
    var _S328 : u32 = atomicAdd(&(atom_0[_S327]), u32(1));
    var _S329 : u32 = atomicAdd(&(atom_0[_S327 + u32(1)]), u32(1));
    event_broken_0(b_51);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_frame_begin(@builtin(global_invocation_id) id_10 : vec3<u32>)
{
    var _S330 : u32 = w_frame_0();
    work_0[_S330] = u32(1) - work_0[_S330];
    var _S331 : u32 = _S330 + u32(1);
    work_0[_S331] = work_0[_S331] + u32(1);
    var _S332 : u32 = _S330 + u32(2);
    work_0[_S332] = work_0[_S332] + u32(1);
    return;
}

fn groups_of_0( n_3 : u32,  size_0 : u32) -> u32
{
    var _S333 : u32 = (n_3 + size_0 - u32(1)) / size_0;
    return _S333;
}

fn set_args_0( at_12 : u32,  x_4 : u32)
{
    var _S334 : u32 = u32(3) * at_12;
    args_0[_S334] = x_4;
    args_0[_S334 + u32(1)] = u32(1);
    args_0[_S334 + u32(2)] = u32(1);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_quiet(@builtin(global_invocation_id) id_11 : vec3<u32>)
{
    var _S335 : u32 = groups_of_0(params_0.chunk_used_0, u32(64));
    set_args_0(u32(17), _S335);
    var _S336 : u32 = groups_of_0(params_0.bond_used_0, u32(64));
    set_args_0(u32(18), _S336);
    var _S337 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(5) + frame_parity_0()]));
    var _S338 : i32;
    if(_S337 == u32(0))
    {
        _S338 = i32(1);
    }
    else
    {
        _S338 = i32(0);
    }
    args_0[u32(72)] = u32(_S338);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_gate(@builtin(global_invocation_id) id_12 : vec3<u32>)
{
    var _S339 : u32 = a_counters_0();
    var _S340 : u32 = atomicLoad(&(atom_0[_S339]));
    var run_0 : bool = _S340 != u32(0);
    atomicStore(&(atom_0[_S339]), u32(0));
    atomicStore(&(atom_0[_S339 + u32(5) + frame_parity_0()]), u32(0));
    if(run_0)
    {
        var _S341 : u32 = atomicAdd(&(atom_0[_S339 + u32(4)]), u32(1));
    }
    var _S342 : u32;
    if(run_0)
    {
        var _S343 : u32 = groups_of_0(params_0.chunk_used_0, u32(64));
        _S342 = _S343;
    }
    else
    {
        _S342 = u32(0);
    }
    set_args_0(u32(0), _S342);
    if(run_0)
    {
        var _S344 : u32 = groups_of_0(params_0.bond_used_0, u32(64));
        _S342 = _S344;
    }
    else
    {
        _S342 = u32(0);
    }
    set_args_0(u32(1), _S342);
    if(run_0)
    {
        var _S345 : u32 = groups_of_0(params_0.body_count_0, u32(64));
        _S342 = _S345;
    }
    else
    {
        _S342 = u32(0);
    }
    set_args_0(u32(2), _S342);
    if(run_0)
    {
        var _S346 : u32 = groups_of_0(params_0.chunk_used_0, u32(1024));
        _S342 = _S346;
    }
    else
    {
        _S342 = u32(0);
    }
    set_args_0(u32(3), _S342);
    if(run_0)
    {
        var _S347 : u32 = groups_of_0(params_0.body_count_0, u32(1024));
        _S342 = _S347;
    }
    else
    {
        _S342 = u32(0);
    }
    set_args_0(u32(4), _S342);
    var _S348 : i32;
    if(run_0)
    {
        _S348 = i32(1);
    }
    else
    {
        _S348 = i32(0);
    }
    set_args_0(u32(5), u32(_S348));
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
    var _S349 : bool;
    if(!live_0(c_8))
    {
        _S349 = true;
    }
    else
    {
        var _S350 : bool = dirty_0(body_of_0(c_8));
        _S349 = !_S350;
    }
    if(_S349)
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
    var _S351 : bool;
    if(s_7 >= (params_0.body_count_0))
    {
        _S351 = true;
    }
    else
    {
        var _S352 : bool = dirty_0(s_7);
        _S351 = !_S352;
    }
    if(_S351)
    {
        return;
    }
    atomicStore(&(atom_0[a_best_count_0() + s_7]), u32(0));
    atomicStore(&(atom_0[a_best_root_0() + s_7]), u32(4294967295));
    return;
}

fn find_0( x_5 : u32) -> u32
{
    var _S353 : u32 = a_parent_0();
    var _S354 : u32 = atomicLoad(&(atom_0[_S353 + x_5]));
    var p_13 : u32 = _S354;
    var _S355 : u32 = x_5;
    var guard_0 : u32 = u32(0);
    loop
    {
        var _S356 : bool;
        if(guard_0 < u32(1048576))
        {
            _S356 = p_13 != _S355;
        }
        else
        {
            _S356 = false;
        }
        if(_S356)
        {
        }
        else
        {
            break;
        }
        var gp_0 : u32 = atomicLoad(&(atom_0[_S353 + p_13]));
        if(gp_0 != p_13)
        {
            var _S357 : u32 = atomicCompareExchangeWeak(&(atom_0[_S353 + _S355]), p_13, gp_0).old_value;
        }
        var _S358 : u32 = guard_0 + u32(1);
        _S355 = p_13;
        p_13 = gp_0;
        guard_0 = _S358;
    }
    if(p_13 != _S355)
    {
        var _S359 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(4));
    }
    return _S355;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_uf_union(@builtin(global_invocation_id) id_15 : vec3<u32>)
{
    var i_10 : u32 = id_15.x;
    var _S360 : bool;
    if(i_10 >= (params_0.bond_used_0))
    {
        _S360 = true;
    }
    else
    {
        _S360 = work_0[w_alive_0() + i_10] == u32(0);
    }
    if(_S360)
    {
        return;
    }
    var bond_5 : vec4<u32> = bonds_0[i_10];
    var _S361 : u32 = bond_5.x;
    var _S362 : bool = dirty_0(body_of_0(_S361));
    if(!_S362)
    {
        return;
    }
    var _S363 : u32 = bond_5.y;
    var a_8 : u32 = _S361;
    var b_52 : u32 = _S363;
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
        var rb_0 : u32 = find_0(b_52);
        if(ra_0 == rb_0)
        {
            return;
        }
        var _S364 : u32 = max(ra_0, rb_0);
        var _S365 : u32 = min(ra_0, rb_0);
        var _S366 : u32 = atomicCompareExchangeWeak(&(atom_0[a_parent_0() + _S364]), _S364, _S365).old_value;
        var _S367 : u32 = guard_1 + u32(1);
        a_8 = _S364;
        b_52 = _S365;
        guard_1 = _S367;
    }
    var _S368 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(4));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_uf_flatten(@builtin(global_invocation_id) id_16 : vec3<u32>)
{
    var c_9 : u32 = id_16.x;
    var _S369 : bool;
    if(!live_0(c_9))
    {
        _S369 = true;
    }
    else
    {
        var _S370 : bool = dirty_0(body_of_0(c_9));
        _S369 = !_S370;
    }
    if(_S369)
    {
        return;
    }
    var r_22 : u32 = find_0(c_9);
    work_0[w_label_0() + c_9] = r_22;
    var _S371 : u32 = atomicAdd(&(atom_0[a_count_0() + r_22]), u32(1));
    if(((info_0[c_9] & (u32(1)))) != u32(0))
    {
        var _S372 : u32 = atomicOr(&(atom_0[a_anchor_0() + r_22]), u32(1));
    }
    var _S373 : u32 = u32(4) * c_9;
    var c0_1 : vec4<f32> = chunks_0[_S373];
    var c1_0 : vec4<f32> = chunks_0[_S373 + u32(1)];
    var c2_0 : vec4<f32> = chunks_0[_S373 + u32(2)];
    var m_2 : f32 = c0_1.w;
    var d_21 : vec3<f32> = c0_1.xyz - chunks_0[u32(4) * r_22].xyz;
    var dd_0 : f32 = dot(d_21, d_21);
    var at_13 : u32 = a_sums_0() + u32(20) * r_22;
    add64_0(at_13, m_2, params_0.scale_m_0);
    var _S374 : f32 = d_21.x;
    var _S375 : f32 = m_2 * _S374;
    add64_0(at_13 + u32(2), _S375, params_0.scale_s_0);
    var _S376 : f32 = d_21.y;
    var _S377 : f32 = m_2 * _S376;
    add64_0(at_13 + u32(4), _S377, params_0.scale_s_0);
    var _S378 : f32 = d_21.z;
    add64_0(at_13 + u32(6), m_2 * _S378, params_0.scale_s_0);
    add64_0(at_13 + u32(8), c1_0.x + m_2 * (dd_0 - _S374 * _S374), params_0.scale_j_0);
    add64_0(at_13 + u32(10), c1_0.y + m_2 * (dd_0 - _S376 * _S376), params_0.scale_j_0);
    add64_0(at_13 + u32(12), c1_0.z + m_2 * (dd_0 - _S378 * _S378), params_0.scale_j_0);
    add64_0(at_13 + u32(14), c1_0.w - _S375 * _S376, params_0.scale_j_0);
    add64_0(at_13 + u32(16), c2_0.x - _S375 * _S378, params_0.scale_j_0);
    add64_0(at_13 + u32(18), c2_0.y - _S377 * _S378, params_0.scale_j_0);
    return;
}

fn is_root_0( c_10 : u32) -> bool
{
    var _S379 : bool;
    if(live_0(c_10))
    {
        var _S380 : bool = dirty_0(body_of_0(c_10));
        _S379 = _S380;
    }
    else
    {
        _S379 = false;
    }
    if(_S379)
    {
        _S379 = work_0[w_label_0() + c_10] == c_10;
    }
    else
    {
        _S379 = false;
    }
    return _S379;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_best_count(@builtin(global_invocation_id) id_17 : vec3<u32>)
{
    var c_11 : u32 = id_17.x;
    var _S381 : bool = is_root_0(c_11);
    if(!_S381)
    {
        return;
    }
    var _S382 : u32 = atomicLoad(&(atom_0[a_count_0() + c_11]));
    var _S383 : u32 = atomicMax(&(atom_0[a_best_count_0() + body_of_0(c_11)]), _S382);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_best_root(@builtin(global_invocation_id) id_18 : vec3<u32>)
{
    var c_12 : u32 = id_18.x;
    var _S384 : bool = is_root_0(c_12);
    if(!_S384)
    {
        return;
    }
    var s_8 : u32 = body_of_0(c_12);
    var _S385 : u32 = atomicLoad(&(atom_0[a_count_0() + c_12]));
    var _S386 : u32 = atomicLoad(&(atom_0[a_best_count_0() + s_8]));
    if(_S385 == _S386)
    {
        var _S387 : u32 = atomicMin(&(atom_0[a_best_root_0() + s_8]), c_12);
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
    var _S388 : bool = is_root_0(c_13);
    var _S389 : bool;
    if(_S388)
    {
        var _S390 : u32 = atomicLoad(&(atom_0[a_best_root_0() + body_of_0(c_13)]));
        _S389 = _S390 != c_13;
    }
    else
    {
        _S389 = false;
    }
    var _S391 : u32;
    if(_S389)
    {
        _S391 = u32(1);
    }
    else
    {
        _S391 = u32(0);
    }
    work_0[w_new_0() + c_13] = _S391;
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
    var _S392 : u32 = group_0.x;
    var _S393 : u32 = u32(1024) * _S392 + u32(4) * t_9;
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
        if((_S393 + j_6) < (scan_0.n_0))
        {
            step_4 = work_0[scan_0.in_base_0 + _S393 + j_6];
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
    var _S394 : u32 = g_scan_0[t_9] - sum_2;
    j_6 = u32(0);
    add_0 = _S394;
    loop
    {
        if(j_6 < u32(4))
        {
        }
        else
        {
            break;
        }
        if((_S393 + j_6) < (scan_0.n_0))
        {
            work_0[scan_0.out_base_0 + _S393 + j_6] = add_0;
        }
        var run_1 : u32 = add_0 + v_11[j_6];
        j_6 = j_6 + u32(1);
        add_0 = run_1;
    }
    if(t_9 == u32(255))
    {
        work_0[scan_0.block_base_0 + _S392] = g_scan_0[i32(255)];
    }
    return;
}

@compute
@workgroup_size(1024, 1, 1)
fn fr_scan_top(@builtin(local_invocation_id) thread_3 : vec3<u32>)
{
    var t_10 : u32 = thread_3.x;
    var blocks_0 : u32 = (scan_0.n_0 + u32(1023)) / u32(1024);
    var _S395 : bool = t_10 < blocks_0;
    var v_12 : u32;
    if(_S395)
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
    if(_S395)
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
    var _S396 : bool;
    if(s_9 >= (params_0.body_count_0))
    {
        _S396 = true;
    }
    else
    {
        _S396 = work_0[w_free_0() + s_9] == u32(0);
    }
    if(_S396)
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
    var _S397 : bool = is_root_0(c_14);
    if(!_S397)
    {
        return;
    }
    var s_10 : u32 = body_of_0(c_14);
    var _S398 : u32 = atomicLoad(&(atom_0[a_best_root_0() + s_10]));
    var slot_11 : u32;
    if(_S398 != c_14)
    {
        var k_25 : u32 = work_0[w_rank_0() + c_14];
        if(work_0[w_rank_0() + c_14] < (free_total_0()))
        {
            var slot_12 : u32 = work_0[w_free_list_0() + k_25];
            work_0[w_free_0() + work_0[w_free_list_0() + k_25]] = u32(0);
            var _S399 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(2)]), u32(1));
            slot_11 = slot_12;
        }
        else
        {
            var _S400 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(1));
            slot_11 = s_10;
        }
    }
    else
    {
        slot_11 = s_10;
    }
    work_0[w_slot_0() + c_14] = slot_11;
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
    var q_19 : Quat_0;
    if(m22_0 <= 0.0f)
    {
        var dif10_0 : f32 = m11_0 - m00_0;
        var omm22_0 : f32 = 1.0f - m22_0;
        if(dif10_0 <= 0.0f)
        {
            var f_4 : f32 = omm22_0 - dif10_0;
            var inv_0 : f32 = 0.5f / sqrt(f_4);
            q_19.x_0 = f_4 * inv_0;
            q_19.y_0 = (m01_0 + m10_0) * inv_0;
            q_19.z_0 = (m02_0 + m20_0) * inv_0;
            q_19.w_0 = (m12_0 - m21_0) * inv_0;
        }
        else
        {
            var f_5 : f32 = omm22_0 + dif10_0;
            var inv_1 : f32 = 0.5f / sqrt(f_5);
            q_19.x_0 = (m01_0 + m10_0) * inv_1;
            q_19.y_0 = f_5 * inv_1;
            q_19.z_0 = (m12_0 + m21_0) * inv_1;
            q_19.w_0 = (m20_0 - m02_0) * inv_1;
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
            q_19.x_0 = (m02_0 + m20_0) * inv_2;
            q_19.y_0 = (m12_0 + m21_0) * inv_2;
            q_19.z_0 = f_6 * inv_2;
            q_19.w_0 = (m01_0 - m10_0) * inv_2;
        }
        else
        {
            var f_7 : f32 = opm22_0 + sum10_0;
            var inv_3 : f32 = 0.5f / sqrt(f_7);
            q_19.x_0 = (m12_0 - m21_0) * inv_3;
            q_19.y_0 = (m20_0 - m02_0) * inv_3;
            q_19.z_0 = (m01_0 - m10_0) * inv_3;
            q_19.w_0 = f_7 * inv_3;
        }
    }
    return q_19;
}

fn principal_axes_0( r0_0 : vec3<f32>,  r1_2 : vec3<f32>,  r2_2 : vec3<f32>,  rot_0 : ptr<function, Quat_0>,  moments_0 : ptr<function, vec3<f32>>)
{
    var _S401 : array<f32, i32(3)> = array<f32, i32(3)>( r0_0.x, r0_0.y, r0_0.z );
    var _S402 : array<f32, i32(3)> = array<f32, i32(3)>( r1_2.x, r1_2.y, r1_2.z );
    var _S403 : array<f32, i32(3)> = array<f32, i32(3)>( r2_2.x, r2_2.y, r2_2.z );
    var a_9 : array<array<f32, i32(3)>, i32(3)>;
    a_9[i32(0)] = _S401;
    a_9[i32(1)] = _S402;
    a_9[i32(2)] = _S403;
    var _S404 : array<f32, i32(3)> = array<f32, i32(3)>( 1.0f, 0.0f, 0.0f );
    var _S405 : array<f32, i32(3)> = array<f32, i32(3)>( 0.0f, 1.0f, 0.0f );
    var _S406 : array<f32, i32(3)> = array<f32, i32(3)>( 0.0f, 0.0f, 1.0f );
    var v_13 : array<array<f32, i32(3)>, i32(3)>;
    v_13[i32(0)] = _S404;
    v_13[i32(1)] = _S405;
    v_13[i32(2)] = _S406;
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
        var q_20 : u32;
        if((abs(a_9[i32(0)][i32(2)])) > (abs(a_9[u32(0)][u32(1)])))
        {
            q_20 = u32(2);
        }
        else
        {
            q_20 = u32(1);
        }
        var p_14 : u32;
        var q_21 : u32;
        if((abs(a_9[i32(1)][i32(2)])) > (abs(a_9[u32(0)][q_20])))
        {
            p_14 = u32(1);
            q_21 = u32(2);
        }
        else
        {
            p_14 = u32(0);
            q_21 = q_20;
        }
        if((abs(a_9[p_14][q_21])) <= (9.99999982451670044e-15f * max(max(abs(a_9[i32(0)][i32(0)]), abs(a_9[i32(1)][i32(1)])), max(abs(a_9[i32(2)][i32(2)]), 1.00000000317107685e-30f))))
        {
            break;
        }
        var theta_0 : f32 = 0.5f * atan2(2.0f * a_9[p_14][q_21], a_9[q_21][q_21] - a_9[p_14][p_14]);
        var s_11 : f32 = sin(theta_0);
        var c_15 : f32 = cos(theta_0);
        var app_0 : f32 = a_9[p_14][p_14];
        var aqq_0 : f32 = a_9[q_21][q_21];
        var apq_0 : f32 = a_9[p_14][q_21];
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
            var _S407 : bool;
            if(k_26 != p_14)
            {
                _S407 = k_26 != q_21;
            }
            else
            {
                _S407 = false;
            }
            if(_S407)
            {
                var kp_0 : f32 = a_9[k_26][p_14];
                var kq_0 : f32 = a_9[k_26][q_21];
                var _S408 : f32 = c_15 * a_9[k_26][p_14] - s_11 * a_9[k_26][q_21];
                a_9[k_26][p_14] = _S408;
                a_9[p_14][k_26] = _S408;
                var _S409 : f32 = s_11 * kp_0 + c_15 * kq_0;
                a_9[k_26][q_21] = _S409;
                a_9[q_21][k_26] = _S409;
            }
            k_26 = k_26 + u32(1);
        }
        var _S410 : f32 = c_15 * c_15;
        var _S411 : f32 = 2.0f * s_11 * c_15 * apq_0;
        var _S412 : f32 = s_11 * s_11;
        a_9[p_14][p_14] = _S410 * app_0 - _S411 + _S412 * aqq_0;
        a_9[q_21][q_21] = _S412 * app_0 + _S411 + _S410 * aqq_0;
        a_9[p_14][q_21] = 0.0f;
        a_9[q_21][p_14] = 0.0f;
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
            var kq_1 : f32 = v_13[row_1][q_21];
            v_13[row_1][p_14] = c_15 * v_13[row_1][p_14] - s_11 * v_13[row_1][q_21];
            v_13[row_1][q_21] = s_11 * kp_1 + c_15 * kq_1;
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

fn rot_to_rubble_0( q_22 : Quat_0) -> Quat_0
{
    var axes_1 : Quat_0;
    axes_1.w_0 = 0.70710676908493042f;
    axes_1.x_0 = -0.70710676908493042f;
    axes_1.y_0 = 0.0f;
    axes_1.z_0 = 0.0f;
    return normalized_0(quat_mul_0(axes_1, q_22));
}

fn stage_0( c_16 : u32) -> u32
{
    return u32(2) * params_0.body_count_0 + u32(9) * c_16;
}

fn quat_vec_0( q_23 : Quat_0) -> vec4<f32>
{
    return vec4<f32>(q_23.x_0, q_23.y_0, q_23.z_0, q_23.w_0);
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
    var _S413 : bool = is_root_0(c_17);
    if(!_S413)
    {
        return;
    }
    var parent_0 : u32 = body_of_0(c_17);
    var pb_2 : u32 = u32(7) * parent_0;
    var at_14 : u32 = a_sums_0() + u32(20) * c_17;
    var mass_1 : f32 = read64_0(at_14, params_0.scale_m_0);
    var _S414 : f32 = read64_0(at_14 + u32(2), params_0.scale_s_0);
    var _S415 : f32 = read64_0(at_14 + u32(4), params_0.scale_s_0);
    var _S416 : f32 = read64_0(at_14 + u32(6), params_0.scale_s_0);
    var d_22 : vec3<f32> = vec3<f32>(_S414, _S415, _S416) / vec3<f32>(max(mass_1, 1.00000000317107685e-30f));
    var jxx_0 : f32 = read64_0(at_14 + u32(8), params_0.scale_j_0);
    var jyy_0 : f32 = read64_0(at_14 + u32(10), params_0.scale_j_0);
    var jzz_0 : f32 = read64_0(at_14 + u32(12), params_0.scale_j_0);
    var jxy_0 : f32 = read64_0(at_14 + u32(14), params_0.scale_j_0);
    var jxz_0 : f32 = read64_0(at_14 + u32(16), params_0.scale_j_0);
    var jyz_0 : f32 = read64_0(at_14 + u32(18), params_0.scale_j_0);
    var dd_1 : f32 = dot(d_22, d_22);
    var _S417 : f32 = d_22.x;
    var _S418 : f32 = mass_1 * _S417;
    var _S419 : f32 = d_22.y;
    var _S420 : f32 = jxy_0 + _S418 * _S419;
    var _S421 : f32 = d_22.z;
    var _S422 : f32 = jxz_0 + _S418 * _S421;
    var _S423 : f32 = jyz_0 + mass_1 * _S419 * _S421;
    var com_7 : vec3<f32> = chunks_0[u32(4) * c_17].xyz + d_22;
    var principal_0 : Quat_0;
    var moments_1 : vec3<f32>;
    principal_axes_0(vec3<f32>(jxx_0 - mass_1 * (dd_1 - _S417 * _S417), _S420, _S422), vec3<f32>(_S420, jyy_0 - mass_1 * (dd_1 - _S419 * _S419), _S423), vec3<f32>(_S422, _S423, jzz_0 - mass_1 * (dd_1 - _S421 * _S421)), &(principal_0), &(moments_1));
    var _S424 : u32 = atomicLoad(&(atom_0[a_anchor_0() + c_17]));
    var anchored_0 : bool = _S424 != u32(0);
    var q_24 : Quat_0;
    var origin_11 : vec3<f32>;
    structure_pose_6(parent_0, pb_2, &(q_24), &(origin_11));
    var p_parent_0 : vec3<f32> = bodies_0[pb_2].xyz;
    var v_parent_0 : vec3<f32> = bodies_0[pb_2 + u32(3)].xyz;
    var w_parent_0 : vec3<f32> = bodies_0[pb_2 + u32(4)].xyz;
    var pos_0 : vec3<f32> = to_rubble_0(origin_11 + rotate_0(q_24, com_7));
    var orientation_0 : Quat_0 = rot_to_rubble_0(normalized_0(quat_mul_0(q_24, principal_0)));
    var _S425 : bool;
    if(anchored_0)
    {
        _S425 = true;
    }
    else
    {
        _S425 = !(mass_1 > 0.0f);
    }
    var inv_mass_3 : f32;
    if(_S425)
    {
        inv_mass_3 = 0.0f;
    }
    else
    {
        inv_mass_3 = 1.0f / mass_1;
    }
    var _S426 : vec3<f32> = vec3<f32>(0.0f);
    var inv_inertia_0 : vec3<f32>;
    if(!anchored_0)
    {
        var _S427 : f32;
        if((moments_1.x) > 0.0f)
        {
            _S427 = 1.0f / moments_1.x;
        }
        else
        {
            _S427 = 0.0f;
        }
        var _S428 : f32;
        if((moments_1.y) > 0.0f)
        {
            _S428 = 1.0f / moments_1.y;
        }
        else
        {
            _S428 = 0.0f;
        }
        var _S429 : f32;
        if((moments_1.z) > 0.0f)
        {
            _S429 = 1.0f / moments_1.z;
        }
        else
        {
            _S429 = 0.0f;
        }
        inv_inertia_0 = vec3<f32>(_S427, _S428, _S429);
    }
    else
    {
        inv_inertia_0 = _S426;
    }
    var velocity_0 : vec3<f32>;
    if(anchored_0)
    {
        velocity_0 = _S426;
    }
    else
    {
        velocity_0 = v_parent_0 + cross(w_parent_0, pos_0 - p_parent_0);
    }
    var spin_0 : vec3<f32>;
    if(anchored_0)
    {
        spin_0 = _S426;
    }
    else
    {
        spin_0 = w_parent_0;
    }
    var _S430 : u32;
    if(anchored_0)
    {
        _S430 = u32(0);
    }
    else
    {
        _S430 = u32(9);
    }
    var flags_0 : u32 = (_S430 | (u32(131072)));
    var st_2 : u32 = stage_0(c_17);
    frames_0[st_2] = vec4<f32>(pos_0, inv_mass_3);
    frames_0[st_2 + u32(1)] = quat_vec_0(orientation_0);
    frames_0[st_2 + u32(2)] = vec4<f32>(inv_inertia_0, (bitcast<f32>((flags_0))));
    frames_0[st_2 + u32(3)] = vec4<f32>(velocity_0, 0.0f);
    frames_0[st_2 + u32(4)] = vec4<f32>(spin_0, (bitcast<f32>((frame_step_0()))));
    frames_0[st_2 + u32(5)] = vec4<f32>(0.0f);
    frames_0[st_2 + u32(6)] = vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f);
    frames_0[st_2 + u32(7)] = vec4<f32>(com_7, frames_0[u32(2) * parent_0].w);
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
    var _S431 : bool = is_root_0(c_18);
    if(!_S431)
    {
        return;
    }
    var slot_13 : u32 = work_0[w_slot_0() + c_18];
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
            bodies_0[u32(7) * (slot_13 + region_5 * params_0.max_bodies_0) + w_4] = frames_0[st_3 + w_4];
            w_4 = w_4 + u32(1);
        }
        region_5 = region_5 + u32(1);
    }
    var _S432 : u32 = u32(2) * slot_13;
    var _S433 : u32 = st_3 + u32(7);
    frames_0[_S432] = frames_0[_S433];
    var _S434 : u32 = st_3 + u32(8);
    frames_0[_S432 + u32(1)] = frames_0[_S434];
    if((params_0.ev_frames_cap_0) != u32(0))
    {
        var _S435 : u32 = a_counters_0();
        var i_12 : u32 = atomicAdd(&(atom_0[_S435 + u32(22)]), u32(1));
        if(i_12 < (params_0.ev_frames_cap_0))
        {
            var at_15 : u32 = f_events_0() + u32(3) * i_12;
            frames_0[at_15] = vec4<f32>((bitcast<f32>((slot_13))), 0.0f, 0.0f, 0.0f);
            frames_0[at_15 + u32(1)] = frames_0[_S433];
            frames_0[at_15 + u32(2)] = frames_0[_S434];
        }
        else
        {
            var _S436 : u32 = atomicOr(&(atom_0[_S435 + u32(3)]), u32(128));
        }
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_reparent(@builtin(global_invocation_id) id_25 : vec3<u32>)
{
    var c_19 : u32 = id_25.x;
    var _S437 : bool;
    if(!live_0(c_19))
    {
        _S437 = true;
    }
    else
    {
        var _S438 : bool = dirty_0(body_of_0(c_19));
        _S437 = !_S438;
    }
    if(_S437)
    {
        return;
    }
    var r_23 : u32 = work_0[w_label_0() + c_19];
    var slot_14 : u32 = work_0[w_slot_0() + work_0[w_label_0() + c_19]];
    if(work_0[w_slot_0() + work_0[w_label_0() + c_19]] != (body_of_0(c_19)))
    {
        _S437 = (params_0.ev_moved_cap_0) != u32(0);
    }
    else
    {
        _S437 = false;
    }
    if(_S437)
    {
        var _S439 : u32 = a_counters_0();
        var i_13 : u32 = atomicAdd(&(atom_0[_S439 + u32(21)]), u32(1));
        if(i_13 < (params_0.ev_moved_cap_0))
        {
            var _S440 : u32 = a_moved_0() + u32(2) * i_13;
            atomicStore(&(atom_0[_S440]), c_19);
            atomicStore(&(atom_0[_S440 + u32(1)]), slot_14);
        }
        else
        {
            var _S441 : u32 = atomicOr(&(atom_0[_S439 + u32(3)]), u32(128));
        }
    }
    work_0[w_body_0() + c_19] = slot_14;
    var _S442 : u32 = u32(2) * slot_14;
    var _S443 : vec3<f32> = frames_0[_S442].xyz;
    var _S444 : Quat_0 = conj_0(quat_of_0(frames_0[_S442 + u32(1)]));
    var inv_mass_4 : f32 = bodies_0[u32(7) * slot_14].w;
    var _S445 : f32;
    if(inv_mass_4 > 0.0f)
    {
        _S445 = 1.0f / inv_mass_4;
    }
    else
    {
        _S445 = float_bits_0(u32(2139095040));
    }
    var c2_2 : vec4<f32> = chunks_0[u32(4) * c_19 + u32(2)];
    var first_1 : u32 = (bitcast<u32>((c2_2.z)));
    var _S446 : u32 = (bitcast<u32>((c2_2.w)));
    var _S447 : vec4<f32> = chunks_0[u32(4) * r_23 + u32(3)];
    var p_15 : u32 = first_1;
    loop
    {
        if(p_15 < (first_1 + _S446))
        {
        }
        else
        {
            break;
        }
        var _S448 : u32 = u32(2) * p_15;
        var o_4 : vec4<f32> = parts_0[_S448];
        var col_0 : u32 = (bitcast<u32>((o_4.w)));
        var rot_1 : Quat_0 = quat_of_0(parts_0[_S448 + u32(1)]);
        var _S449 : u32 = u32(4) * col_0;
        colliders_0[_S449] = vec4<f32>((bitcast<f32>((slot_14))), colliders_0[_S449].y, colliders_0[_S449].z, colliders_0[_S449].w);
        var _S450 : u32 = _S449 + u32(1);
        colliders_0[_S450] = vec4<f32>(rotate_0(_S444, o_4.xyz - _S443), colliders_0[_S450].w);
        colliders_0[_S449 + u32(2)] = quat_vec_0(normalized_0(quat_mul_0(_S444, rot_1)));
        var _S451 : u32 = u32(2) * col_0;
        collider_info_0[_S451] = vec4<u32>(collider_info_0[_S451].x, slot_14, collider_info_0[_S451].z, collider_info_0[_S451].w);
        collider_info_0[_S451 + u32(1)] = vec4<u32>((bitcast<u32>((_S445))), (bitcast<u32>((_S447.x))), (bitcast<u32>((_S447.w))), u32(0));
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

fn slot_color_0( slot_15 : u32) -> vec3<f32>
{
    var h_5 : f32 = fract(f32(slot_15) * 0.6180340051651001f) * 6.0f;
    var f_8 : f32 = fract(h_5);
    var q_25 : f32 = 0.92000001668930054f * (1.0f - 0.62000000476837158f * f_8);
    var t_11 : f32 = 0.92000001668930054f * (1.0f - 0.62000000476837158f * (1.0f - f_8));
    var k_27 : u32 = u32(h_5);
    var _S452 : vec3<f32>;
    if(k_27 == u32(0))
    {
        _S452 = vec3<f32>(0.92000001668930054f, t_11, 0.34959998726844788f);
    }
    else
    {
        if(k_27 == u32(1))
        {
            _S452 = vec3<f32>(q_25, 0.92000001668930054f, 0.34959998726844788f);
        }
        else
        {
            if(k_27 == u32(2))
            {
                _S452 = vec3<f32>(0.34959998726844788f, 0.92000001668930054f, t_11);
            }
            else
            {
                if(k_27 == u32(3))
                {
                    _S452 = vec3<f32>(0.34959998726844788f, q_25, 0.92000001668930054f);
                }
                else
                {
                    if(k_27 == u32(4))
                    {
                        _S452 = vec3<f32>(t_11, 0.34959998726844788f, 0.92000001668930054f);
                    }
                    else
                    {
                        _S452 = vec3<f32>(0.92000001668930054f, 0.34959998726844788f, q_25);
                    }
                }
            }
        }
    }
    return _S452;
}

fn write_object_0( o_5 : u32,  q_26 : Quat_0,  t_12 : vec3<f32>,  color_0 : vec4<f32>)
{
    var x_7 : vec3<f32> = rotate_0(q_26, vec3<f32>(1.0f, 0.0f, 0.0f));
    var y_2 : vec3<f32> = rotate_0(q_26, vec3<f32>(0.0f, 1.0f, 0.0f));
    var z_3 : vec3<f32> = rotate_0(q_26, vec3<f32>(0.0f, 0.0f, 1.0f));
    var _S453 : u32 = u32(4) * o_5;
    objects_0[_S453] = vec4<f32>(x_7.x, y_2.x, z_3.x, t_12.x);
    objects_0[_S453 + u32(1)] = vec4<f32>(x_7.y, y_2.y, z_3.y, t_12.y);
    objects_0[_S453 + u32(2)] = vec4<f32>(x_7.z, y_2.z, z_3.z, t_12.z);
    objects_0[_S453 + u32(3)] = color_0;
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
    var _S454 : u32 = u32(3) * k_28;
    var v0_0 : vec4<f32> = view_chunks_0[_S454];
    var _S455 : u32 = (bitcast<u32>((v0_0.w)));
    if(_S455 == u32(4294967295))
    {
        return;
    }
    var slot_16 : u32 = body_of_0(k_28);
    var b_53 : u32 = u32(7) * slot_16;
    var q_27 : Quat_0;
    var origin_12 : vec3<f32>;
    structure_pose_6(slot_16, b_53, &(q_27), &(origin_12));
    var _S456 : u32 = _S454 + u32(2);
    var base_2 : vec3<f32> = view_chunks_0[_S456].xyz;
    var fixed_0 : bool = (bodies_0[b_53].w) == 0.0f;
    var _S457 : bool;
    if((view_0.mode_0) == u32(0))
    {
        _S457 = true;
    }
    else
    {
        _S457 = (view_0.mode_0) == u32(3);
    }
    var surface_0 : f32;
    if(_S457)
    {
        surface_0 = max(view_chunks_0[_S456].w, 1.0f);
    }
    else
    {
        surface_0 = 1.0f;
    }
    var color_1 : vec3<f32>;
    if((view_0.mode_0) == u32(1))
    {
        var _S458 : f32 = max(length(bodies_0[b_53 + u32(3)].xyz), length(bodies_0[b_53 + u32(4)].xyz));
        if(fixed_0)
        {
            color_1 = vec3<f32>(0.44999998807907104f, 0.44999998807907104f, 0.47999998927116394f);
        }
        else
        {
            if(_S458 > (view_0.rest_speed_0))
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
            color_1 = slot_color_0(slot_16);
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
                    color_1 = vec3<f32>(0.44999998807907104f) * base_2 + vec3<f32>(0.55000001192092896f) * slot_color_0(slot_16);
                }
            }
        }
    }
    write_object_0(_S455, normalized_0(quat_mul_0(q_27, quat_of_0(view_chunks_0[_S454 + u32(1)]))), origin_12 + rotate_0(q_27, v0_0.xyz), vec4<f32>(color_1, surface_0));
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
    var b_54 : u32 = u32(7) * shot_bodies_0[i_14];
    var o_6 : u32 = view_0.impactor_base_0 + i_14;
    if((bodies_0[b_54].w) == 0.0f)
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
    write_object_0(o_6, rot_from_rubble_0(quat_of_0(bodies_0[b_54 + u32(1)])), from_rubble_0(bodies_0[b_54].xyz), vec4<f32>(0.30000001192092896f, 0.31000000238418579f, 0.34000000357627869f, 4.0f));
    return;
}

fn chunk_world_0( k_29 : u32) -> vec3<f32>
{
    var slot_17 : u32 = body_of_0(k_29);
    var q_28 : Quat_0;
    var origin_13 : vec3<f32>;
    structure_pose_4(slot_17, u32(7) * slot_17, &(q_28), &(origin_13));
    return origin_13 + rotate_0(q_28, view_chunks_0[u32(3) * k_29].xyz);
}

fn write_line_vertex_0( v_14 : u32,  p_16 : vec3<f32>)
{
    var _S459 : u32 = u32(7) * v_14;
    lines_0[_S459] = p_16.x;
    lines_0[_S459 + u32(1)] = p_16.y;
    lines_0[_S459 + u32(2)] = p_16.z;
    lines_0[_S459 + u32(3)] = 1.0f;
    lines_0[_S459 + u32(4)] = 0.86000001430511475f;
    lines_0[_S459 + u32(5)] = 0.25f;
    lines_0[_S459 + u32(6)] = 1.0f;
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
    var b_55 : vec3<f32>;
    if(work_0[w_alive_0() + i_15] != u32(0))
    {
        b_55 = chunk_world_0(bond_6.y);
    }
    else
    {
        b_55 = a_10;
    }
    var _S460 : u32 = u32(2) * i_15;
    write_line_vertex_0(_S460, a_10);
    write_line_vertex_0(_S460 + u32(1), b_55);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_reset(@builtin(global_invocation_id) id_30 : vec3<u32>)
{
    var b_56 : u32 = id_30.x;
    if(b_56 >= (params_0.body_count_0))
    {
        return;
    }
    var at_16 : u32 = a_strike_0() + u32(9) * b_56;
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
    frames_0[strike_at_0(b_56)][i32(3)] = 0.0f;
    return;
}

fn chunk_box_world_2( k_30 : u32,  q_29 : ptr<function, Quat_0>) -> vec3<f32>
{
    var slot_18 : u32 = body_of_0(k_30);
    var origin_14 : vec3<f32>;
    structure_pose_0(slot_18, u32(7) * slot_18, &((*q_29)), &(origin_14));
    return origin_14 + rotate_0((*q_29), geometry_0[u32(3) * k_30].xyz);
}

fn chunk_box_world_3( k_31 : u32,  q_30 : ptr<function, Quat_0>) -> vec3<f32>
{
    var slot_19 : u32 = body_of_0(k_31);
    var origin_15 : vec3<f32>;
    structure_pose_6(slot_19, u32(7) * slot_19, &((*q_30)), &(origin_15));
    return origin_15 + rotate_0((*q_30), geometry_0[u32(3) * k_31].xyz);
}

fn ordered_0( f_9 : f32) -> u32
{
    var u_7 : u32 = (bitcast<u32>((f_9)));
    var _S461 : u32;
    if(((u_7 & (u32(2147483648)))) != u32(0))
    {
        _S461 = ~u_7;
    }
    else
    {
        _S461 = (u_7 | (u32(2147483648)));
    }
    return _S461;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_bounds(@builtin(global_invocation_id) id_31 : vec3<u32>)
{
    var k_32 : u32 = id_31.x;
    var _S462 : bool;
    if(!live_0(k_32))
    {
        _S462 = true;
    }
    else
    {
        _S462 = (params_0.shot_count_0) == u32(0);
    }
    if(_S462)
    {
        return;
    }
    var q_31 : Quat_0;
    var _S463 : vec3<f32> = chunk_box_world_3(k_32, &(q_31));
    var _S464 : f32 = geometry_0[u32(3) * k_32].w;
    var _S465 : u32 = a_strike_0() + u32(9) * body_of_0(k_32);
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
        var _S466 : u32 = ax_1;
        var _S467 : u32 = atomicMin(&(atom_0[_S465 + ax_1]), ordered_0(_S463[ax_1] - _S464));
        var _S468 : u32 = atomicMax(&(atom_0[_S465 + u32(3) + ax_1]), ordered_0(_S463[_S466] + _S464));
        ax_1 = ax_1 + u32(1);
    }
    return;
}

fn unordered_0( u_8 : u32) -> f32
{
    var _S469 : u32;
    if(((u_8 & (u32(2147483648)))) != u32(0))
    {
        _S469 = (u_8 & (u32(2147483647)));
    }
    else
    {
        _S469 = ~u_8;
    }
    return (bitcast<f32>((_S469)));
}

fn shot_motion_0( k_33 : u32,  c_20 : ptr<function, vec3<f32>>,  vs_0 : ptr<function, vec3<f32>>,  q_32 : ptr<function, Quat_0>)
{
    var _S470 : u32 = u32(5) * k_33;
    var slot_20 : u32 = (bitcast<u32>((shots_0[_S470].x)));
    var sb_1 : u32 = u32(7) * slot_20;
    (*c_20) = from_rubble_0(bodies_0[sb_1].xyz);
    (*vs_0) = from_rubble_0(bodies_0[sb_1 + u32(3)].xyz);
    var _S471 : u32 = sb_1 + u32(1);
    (*q_32) = rot_from_rubble_0(quat_of_0(bodies_0[_S471]));
    var fixed_at_0 : vec4<f32> = shots_0[_S470 + u32(2)];
    var _S472 : f32 = fixed_at_0.w;
    if(_S472 == 0.0f)
    {
        return;
    }
    var p_17 : vec3<f32>;
    if(_S472 == 1.0f)
    {
        var qs_0 : Quat_0;
        var os_0 : vec3<f32>;
        structure_pose_0(slot_20, sb_1, &(qs_0), &(os_0));
        p_17 = os_0 + rotate_0(qs_0, fixed_at_0.xyz);
    }
    else
    {
        var qb_0 : Quat_0 = quat_of_0(bodies_0[_S471]);
        var _S473 : vec3<f32> = from_rubble_0(bodies_0[sb_1].xyz + rotate_0(qb_0, fixed_at_0.xyz));
        (*q_32) = normalized_0(rot_from_rubble_0(quat_mul_0(qb_0, quat_of_0(shots_0[_S470 + u32(3)]))));
        p_17 = _S473;
    }
    (*vs_0) = (*vs_0) + cross(from_rubble_0(bodies_0[sb_1 + u32(4)].xyz), p_17 - (*c_20));
    (*c_20) = p_17;
    return;
}

fn shot_motion_1( k_34 : u32,  c_21 : ptr<function, vec3<f32>>,  vs_1 : ptr<function, vec3<f32>>,  q_33 : ptr<function, Quat_0>)
{
    var _S474 : u32 = u32(5) * k_34;
    var slot_21 : u32 = (bitcast<u32>((shots_0[_S474].x)));
    var sb_2 : u32 = u32(7) * slot_21;
    (*c_21) = from_rubble_0(bodies_0[sb_2].xyz);
    (*vs_1) = from_rubble_0(bodies_0[sb_2 + u32(3)].xyz);
    var _S475 : u32 = sb_2 + u32(1);
    (*q_33) = rot_from_rubble_0(quat_of_0(bodies_0[_S475]));
    var fixed_at_1 : vec4<f32> = shots_0[_S474 + u32(2)];
    var _S476 : f32 = fixed_at_1.w;
    if(_S476 == 0.0f)
    {
        return;
    }
    var p_18 : vec3<f32>;
    if(_S476 == 1.0f)
    {
        var qs_1 : Quat_0;
        var os_1 : vec3<f32>;
        structure_pose_6(slot_21, sb_2, &(qs_1), &(os_1));
        p_18 = os_1 + rotate_0(qs_1, fixed_at_1.xyz);
    }
    else
    {
        var qb_1 : Quat_0 = quat_of_0(bodies_0[_S475]);
        var _S477 : vec3<f32> = from_rubble_0(bodies_0[sb_2].xyz + rotate_0(qb_1, fixed_at_1.xyz));
        (*q_33) = normalized_0(rot_from_rubble_0(quat_mul_0(qb_1, quat_of_0(shots_0[_S474 + u32(3)]))));
        p_18 = _S477;
    }
    (*vs_1) = (*vs_1) + cross(from_rubble_0(bodies_0[sb_2 + u32(4)].xyz), p_18 - (*c_21));
    (*c_21) = p_18;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_find(@builtin(global_invocation_id) id_32 : vec3<u32>)
{
    var b_57 : u32 = id_32.x;
    var _S478 : bool;
    if(b_57 >= (params_0.body_count_0))
    {
        _S478 = true;
    }
    else
    {
        _S478 = (params_0.shot_count_0) == u32(0);
    }
    if(_S478)
    {
        return;
    }
    var at_17 : u32 = a_strike_0() + u32(9) * b_57;
    var _S479 : u32 = atomicLoad(&(atom_0[at_17]));
    if(_S479 == u32(4294967295))
    {
        return;
    }
    var _S480 : u32 = atomicLoad(&(atom_0[at_17]));
    var _S481 : f32 = unordered_0(_S480);
    var _S482 : u32 = atomicLoad(&(atom_0[at_17 + u32(1)]));
    var _S483 : f32 = unordered_0(_S482);
    var _S484 : u32 = atomicLoad(&(atom_0[at_17 + u32(2)]));
    var _S485 : vec3<f32> = vec3<f32>(_S481, _S483, unordered_0(_S484));
    var _S486 : u32 = atomicLoad(&(atom_0[at_17 + u32(3)]));
    var _S487 : f32 = unordered_0(_S486);
    var _S488 : u32 = atomicLoad(&(atom_0[at_17 + u32(4)]));
    var _S489 : f32 = unordered_0(_S488);
    var _S490 : u32 = atomicLoad(&(atom_0[at_17 + u32(5)]));
    var _S491 : vec3<f32> = vec3<f32>(_S487, _S489, unordered_0(_S490));
    var _S492 : vec3<f32> = from_rubble_0(bodies_0[u32(7) * b_57 + u32(3)].xyz);
    var _S493 : f32 = float_bits_0(u32(2139095040));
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
        var slot_22 : u32 = (bitcast<u32>((info_2.x)));
        if((bodies_0[u32(7) * slot_22].w) == 0.0f)
        {
            _S478 = true;
        }
        else
        {
            _S478 = slot_22 == b_57;
        }
        if(_S478)
        {
            k_35 = k_35 + u32(1);
            continue;
        }
        var c_22 : vec3<f32>;
        var vs_2 : vec3<f32>;
        var qs_2 : Quat_0;
        shot_motion_1(k_35, &(c_22), &(vs_2), &(qs_2));
        var rel_3 : vec3<f32> = vs_2 - _S492;
        if(!((length(rel_3)) > (params_0.strike_speed_0)))
        {
            k_35 = k_35 + u32(1);
            continue;
        }
        var _S494 : vec3<f32> = vec3<f32>(info_2.y);
        var _S495 : vec3<f32> = _S485 - _S494;
        var _S496 : vec3<f32> = _S491 + _S494;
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
            var _S497 : u32 = ax_2;
            if((abs(rel_3[ax_2])) < 9.999999960041972e-13f)
            {
                var _S498 : bool;
                if((c_22[ax_2]) < (_S495[ax_2]))
                {
                    _S498 = true;
                }
                else
                {
                    _S498 = (c_22[ax_2]) > (_S496[ax_2]);
                }
                var t0_2 : f32;
                if(_S498)
                {
                    t0_2 = _S493;
                }
                else
                {
                    t0_2 = t0_1;
                }
                t0_1 = t0_2;
                ax_2 = ax_2 + u32(1);
                continue;
            }
            var ta_1 : f32 = (_S495[ax_2] - c_22[ax_2]) / rel_3[_S497];
            var tb_1 : f32 = (_S496[ax_2] - c_22[ax_2]) / rel_3[_S497];
            var _S499 : f32 = min(t1_1, max(ta_1, tb_1));
            t0_1 = max(t0_1, min(ta_1, tb_1));
            t1_1 = _S499;
            ax_2 = ax_2 + u32(1);
        }
        if(t0_1 <= t1_1)
        {
            var st_4 : u32 = strike_at_0(b_57);
            frames_0[st_4] = vec4<f32>(c_22, f32(k_35 + u32(1)));
            frames_0[st_4 + u32(1)] = vec4<f32>(rel_3, t0_1);
            var _S500 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(23)]), u32(1));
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
    var _S501 : u32 = a_counters_0() + u32(23);
    var _S502 : u32 = atomicLoad(&(atom_0[_S501]));
    var hit_0 : bool = _S502 != u32(0);
    atomicStore(&(atom_0[_S501]), u32(0));
    var il_x_0 : u32;
    if(hit_0)
    {
        var _S503 : u32 = groups_of_0(params_0.chunk_used_0, u32(64));
        il_x_0 = _S503;
    }
    else
    {
        il_x_0 = u32(0);
    }
    set_args_0(u32(25), il_x_0);
    if(hit_0)
    {
        var _S504 : u32 = groups_of_0(params_0.bond_used_0, u32(64));
        il_x_0 = _S504;
    }
    else
    {
        il_x_0 = u32(0);
    }
    set_args_0(u32(26), il_x_0);
    if(hit_0)
    {
        var _S505 : u32 = groups_of_0(params_0.body_count_0, u32(64));
        il_x_0 = _S505;
    }
    else
    {
        il_x_0 = u32(0);
    }
    set_args_0(u32(27), il_x_0);
    if(hit_0)
    {
        var _S506 : u32 = groups_of_0(params_0.shot_count_0, u32(64));
        il_x_0 = _S506;
    }
    else
    {
        il_x_0 = u32(0);
    }
    set_args_0(u32(28), il_x_0);
    var _S507 : i32;
    if(hit_0)
    {
        _S507 = i32(1);
    }
    else
    {
        _S507 = i32(0);
    }
    set_args_0(u32(29), u32(_S507));
    var b_58 : u32 = params_0.body_count_0;
    var _S508 : bool;
    if(hit_0)
    {
        _S508 = b_58 > u32(0);
    }
    else
    {
        _S508 = false;
    }
    if(_S508)
    {
        il_x_0 = min(b_58, u32(65535));
    }
    else
    {
        il_x_0 = u32(0);
    }
    if(hit_0)
    {
        _S508 = b_58 > u32(0);
    }
    else
    {
        _S508 = false;
    }
    var il_y_0 : u32;
    if(_S508)
    {
        il_y_0 = (b_58 + u32(65535) - u32(1)) / u32(65535);
    }
    else
    {
        il_y_0 = u32(1);
    }
    args_0[u32(90)] = il_x_0;
    args_0[u32(91)] = il_y_0;
    args_0[u32(92)] = u32(1);
    var _S509 : u32 = min(params_0.shot_count_0, u32(1024));
    if(hit_0)
    {
        il_x_0 = _S509;
    }
    else
    {
        il_x_0 = u32(0);
    }
    set_args_0(u32(31), il_x_0);
    return;
}

fn struck_2( b_59 : u32,  shot_5 : ptr<function, u32>) -> bool
{
    var k_36 : u32 = u32(frames_0[strike_at_0(b_59)].w);
    (*shot_5) = k_36 - u32(1);
    return k_36 != u32(0);
}

fn shot_is_box_0( k_37 : u32) -> bool
{
    return (shots_0[u32(5) * k_37 + u32(2)].w) == 2.0f;
}

fn box_extent_0( q_34 : Quat_0,  half_2 : vec3<f32>,  axis_1 : vec3<f32>) -> f32
{
    return half_2.x * abs(dot(rotate_0(q_34, vec3<f32>(1.0f, 0.0f, 0.0f)), axis_1)) + half_2.y * abs(dot(rotate_0(q_34, vec3<f32>(0.0f, 1.0f, 0.0f)), axis_1)) + half_2.z * abs(dot(rotate_0(q_34, vec3<f32>(0.0f, 0.0f, 1.0f)), axis_1));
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
    var _S510 : bool;
    if(!live_0(k_38))
    {
        _S510 = true;
    }
    else
    {
        _S510 = (params_0.shot_count_0) == u32(0);
    }
    if(_S510)
    {
        return;
    }
    var b_60 : u32 = body_of_0(k_38);
    var shot_6 : u32;
    var _S511 : bool = struck_2(b_60, &(shot_6));
    if(!_S511)
    {
        return;
    }
    var _S512 : u32 = strike_at_0(b_60);
    var s1_4 : vec4<f32> = frames_0[_S512 + u32(1)];
    var from_1 : vec3<f32> = frames_0[_S512].xyz;
    var rel_5 : vec3<f32> = frames_0[_S512 + u32(1)].xyz;
    var d_23 : vec3<f32> = rel_5 / vec3<f32>(max(length(rel_5), 9.999999960041972e-13f));
    var _S513 : f32 = shots_0[u32(5) * shot_6].y;
    var q_35 : Quat_0;
    var cc_1 : vec3<f32> = chunk_box_world_3(k_38, &(q_35));
    var _S514 : u32 = u32(3) * k_38;
    var _S515 : Quat_0 = normalized_0(quat_mul_0(q_35, quat_of_0(geometry_0[_S514 + u32(2)])));
    var _S516 : vec3<f32> = geometry_0[_S514 + u32(1)].xyz;
    var _S517 : f32 = float_bits_0(u32(2139095040));
    var t_in_8 : f32 = 0.0f;
    var t_out_1 : f32 = params_0.dt_0;
    var i_16 : u32;
    if(shot_is_box_0(shot_6))
    {
        var c_23 : vec3<f32>;
        var vs_3 : vec3<f32>;
        var qs_3 : Quat_0;
        shot_motion_1(shot_6, &(c_23), &(vs_3), &(qs_3));
        var _S518 : vec3<f32> = shots_0[u32(5) * shot_6 + u32(4)].xyz;
        var _S519 : vec3<f32> = from_1 - cc_1;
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
            var _S520 : vec3<f32> = vec3<f32>(0.0f);
            var e_3 : vec3<f32> = _S520;
            e_3[i_16] = 1.0f;
            var a_11 : vec3<f32> = rotate_0(_S515, e_3);
            var b_61 : vec3<f32> = rotate_0(qs_3, e_3);
            sweep_axis_0(a_11, _S519, rel_5, _S516[i_16] + box_extent_0(qs_3, _S518, a_11), &(t_in_8), &(t_out_1));
            sweep_axis_0(b_61, _S519, rel_5, box_extent_0(_S515, _S516, b_61) + _S518[i_16], &(t_in_8), &(t_out_1));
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
                var f_10 : vec3<f32> = _S520;
                f_10[j_7] = 1.0f;
                var n_4 : vec3<f32> = cross(a_11, rotate_0(qs_3, f_10));
                var len_0 : f32 = length(n_4);
                if(len_0 < 9.99999997475242708e-07f)
                {
                    j_7 = j_7 + u32(1);
                    continue;
                }
                var n_5 : vec3<f32> = n_4 / vec3<f32>(len_0);
                sweep_axis_0(n_5, _S519, rel_5, box_extent_0(_S515, _S516, n_5) + box_extent_0(qs_3, _S518, n_5), &(t_in_8), &(t_out_1));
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
            var axis_3 : vec3<f32> = rotate_0(_S515, e_4);
            var o_8 : f32 = dot(from_1 - cc_1, axis_3);
            var dv_2 : f32 = dot(rel_5, axis_3);
            var ext_3 : f32 = _S516[i_16] + _S513;
            if((abs(dv_2)) < 9.999999960041972e-13f)
            {
                if((abs(o_8)) > ext_3)
                {
                    t_in_8 = _S517;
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
    var at_18 : u32 = a_strike_0() + u32(9) * b_60;
    if(t_in_8 <= t_out_1)
    {
        var _S521 : u32 = atomicMin(&(atom_0[at_18 + u32(6)]), (bitcast<u32>((t_in_8))));
    }
    var r_24 : vec3<f32> = cc_1 - (from_1 + rel_5 * vec3<f32>(s1_4.w));
    var along_1 : f32 = dot(r_24, d_23);
    var _S522 : u32 = (bitcast<u32>((length(r_24 - d_23 * vec3<f32>(along_1)) + abs(along_1) * 0.00100000004749745f)));
    atomicStore(&(atom_0[a_strike_dist_0() + k_38]), _S522);
    var _S523 : u32 = atomicMin(&(atom_0[at_18 + u32(7)]), _S522);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_nearest(@builtin(global_invocation_id) id_35 : vec3<u32>)
{
    var k_39 : u32 = id_35.x;
    var _S524 : bool;
    if(!live_0(k_39))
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
    var b_62 : u32 = body_of_0(k_39);
    var shot_7 : u32;
    if(!struck_2(b_62, &(shot_7)))
    {
        return;
    }
    var at_19 : u32 = a_strike_0() + u32(9) * b_62;
    var _S525 : u32 = atomicLoad(&(atom_0[a_strike_dist_0() + k_39]));
    var _S526 : u32 = atomicLoad(&(atom_0[at_19 + u32(7)]));
    if(_S525 == _S526)
    {
        var _S527 : u32 = atomicMin(&(atom_0[at_19 + u32(8)]), k_39);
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
    var b_63 : u32 = id_36.x;
    var _S528 : bool;
    if(b_63 >= (params_0.body_count_0))
    {
        _S528 = true;
    }
    else
    {
        _S528 = (params_0.shot_count_0) == u32(0);
    }
    if(_S528)
    {
        return;
    }
    var shot_8 : u32;
    var _S529 : bool = struck_2(b_63, &(shot_8));
    if(!_S529)
    {
        return;
    }
    var at_20 : u32 = a_strike_0() + u32(9) * b_63;
    var _S530 : u32 = atomicLoad(&(atom_0[at_20 + u32(6)]));
    var t_in_9 : f32 = (bitcast<f32>((_S530)));
    var entry_9 : u32 = atomicLoad(&(atom_0[at_20 + u32(8)]));
    var st_5 : u32 = strike_at_0(b_63);
    if(!(t_in_9 <= (params_0.dt_0)))
    {
        _S528 = true;
    }
    else
    {
        _S528 = entry_9 == u32(4294967295);
    }
    if(_S528)
    {
        frames_0[st_5][i32(3)] = 0.0f;
        return;
    }
    var rel_6 : vec3<f32> = frames_0[st_5 + u32(1)].xyz;
    var speed_16 : f32 = length(rel_6);
    var d_25 : vec3<f32> = rel_6 / vec3<f32>(max(speed_16, 9.999999960041972e-13f));
    var info_3 : vec4<f32> = shots_0[u32(5) * shot_8];
    var _S531 : f32 = max(info_3.z, 0.00100000004749745f);
    var m_imp_0 : f32 = info_3.w;
    var e_imp_0 : f32 = shots_0[u32(5) * shot_8 + u32(1)].x;
    var contact_19 : vec3<f32> = frames_0[st_5].xyz + rel_6 * vec3<f32>(t_in_9) + d_25 * vec3<f32>(shot_lead_0(shot_8, d_25));
    var inv_mass_5 : f32 = bodies_0[u32(7) * b_63].w;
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
    frames_0[st_5 + u32(2)] = vec4<f32>(contact_19, m_eff_6 * speed_16 / (2.86999988555908203f * pow(m_eff_6 * m_eff_6 / (_S531 * modulus_1 * modulus_1 * max(speed_16, 0.00100000004749745f)), 0.20000000298023224f)));
    return;
}

fn strike_share_breaks_0( bond_7 : vec4<u32>,  contact_20 : vec3<f32>,  force_2 : f32) -> bool
{
    var q_36 : Quat_0;
    var pa_2 : vec3<f32> = chunk_box_world_2(bond_7.x, &(q_36));
    var pb_3 : vec3<f32> = chunk_box_world_2(bond_7.y, &(q_36));
    var dist_0 : f32 = length(vec3<f32>(0.5f) * (pa_2 + pb_3) - contact_20);
    return (force_2 * min(1.0f, (bitcast<f32>((bond_7.w))) / (6.28318548202514648f * max(dist_0 * dist_0, 9.999999960041972e-13f)))) > (bitcast<f32>((bond_7.z)));
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_breaks(@builtin(global_invocation_id) id_37 : vec3<u32>)
{
    var i_17 : u32 = id_37.x;
    var _S532 : bool;
    if(i_17 >= (params_0.bond_used_0))
    {
        _S532 = true;
    }
    else
    {
        _S532 = (params_0.shot_count_0) == u32(0);
    }
    if(_S532)
    {
        _S532 = true;
    }
    else
    {
        _S532 = work_0[w_alive_0() + i_17] == u32(0);
    }
    if(_S532)
    {
        return;
    }
    var bond_8 : vec4<u32> = bonds_0[i_17];
    var b_64 : u32 = body_of_0(bond_8.x);
    var shot_9 : u32;
    if(!struck_2(b_64, &(shot_9)))
    {
        return;
    }
    if(strike_share_breaks_0(bond_8, frames_0[strike_at_0(b_64) + u32(2)].xyz, frames_0[strike_at_0(b_64) + u32(2)].w))
    {
        work_0[w_alive_0() + i_17] = u32(0);
        var _S533 : u32 = atomicOr(&(atom_0[a_dirty_0() + b_64]), u32(1));
        var _S534 : u32 = a_counters_0();
        var _S535 : u32 = atomicAdd(&(atom_0[_S534]), u32(1));
        var _S536 : u32 = atomicAdd(&(atom_0[_S534 + u32(1)]), u32(1));
        event_broken_0(i_17);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_radial(@builtin(global_invocation_id) id_38 : vec3<u32>)
{
    var i_18 : u32 = id_38.x;
    var _S537 : bool;
    if(i_18 >= (params_0.bond_used_0))
    {
        _S537 = true;
    }
    else
    {
        _S537 = (params_0.shot_count_0) == u32(0);
    }
    if(_S537)
    {
        _S537 = true;
    }
    else
    {
        _S537 = work_0[w_alive_0() + i_18] == u32(0);
    }
    if(_S537)
    {
        return;
    }
    var bond_9 : vec4<u32> = bonds_0[i_18];
    var _S538 : u32 = bond_9.x;
    var b_65 : u32 = body_of_0(_S538);
    var shot_10 : u32;
    if(!struck_2(b_65, &(shot_10)))
    {
        return;
    }
    var contact_21 : vec3<f32> = frames_0[strike_at_0(b_65) + u32(2)].xyz;
    var q_37 : Quat_0;
    var pa_3 : vec3<f32> = chunk_box_world_3(_S538, &(q_37));
    var pb_4 : vec3<f32> = chunk_box_world_3(bond_9.y, &(q_37));
    if((length(vec3<f32>(0.5f) * (pa_3 + pb_4) - contact_21)) <= (params_0.strike_radius_0))
    {
        work_0[w_alive_0() + i_18] = u32(0);
        var _S539 : u32 = atomicOr(&(atom_0[a_dirty_0() + b_65]), u32(1));
        var _S540 : u32 = a_counters_0();
        var _S541 : u32 = atomicAdd(&(atom_0[_S540]), u32(1));
        var _S542 : u32 = atomicAdd(&(atom_0[_S540 + u32(1)]), u32(1));
        event_broken_0(i_18);
    }
    return;
}

fn a_lp_0( b_66 : u32) -> u32
{
    return a_strike_0() + u32(9) * params_0.body_count_0 + u32(16) * b_66;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_clear(@builtin(global_invocation_id) id_39 : vec3<u32>)
{
    var b_67 : u32 = id_39.x;
    if(b_67 >= (params_0.body_count_0))
    {
        return;
    }
    var at_21 : u32 = a_lp_0(b_67);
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
    atomicStore(&(atom_0[at_21 + u32(14)]), u32(0));
    atomicStore(&(atom_0[at_21 + u32(15)]), u32(0));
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

fn add64w_0( at_22 : u32,  value_4 : f32,  scale_2 : f32)
{
    var x_8 : f32 = round(value_4 * scale_2);
    var x_9 : f32;
    if(!((abs(x_8)) < 3.99999993722699776e+18f))
    {
        var _S543 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(2));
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
        var _S544 : u32 = ~hi_3;
        if(lo_5 == u32(0))
        {
            lo_4 = u32(1);
        }
        else
        {
            lo_4 = u32(0);
        }
        var _S545 : u32 = _S544 + lo_4;
        lo_4 = lo_5;
        hi_4 = _S545;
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
        var _S546 : u32 = atomicAdd(&(atom_0[at_22 + u32(1)]), hi_5);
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
    var slot_23 : u32 = body_of_0(k_43);
    var q_38 : Quat_0;
    var origin_16 : vec3<f32>;
    structure_pose_6(slot_23, u32(7) * slot_23, &(q_38), &(origin_16));
    var qi_0 : Quat_0 = conj_0(q_38);
    var c0_3 : vec4<f32> = chunks_0[u32(4) * k_43];
    var _S547 : u32 = l_vec_0() + u32(2) * k_43;
    var f_11 : vec3<f32> = rotate_0(qi_0, loads_0[_S547].xyz) + vec3<f32>(c0_3.w) * rotate_0(qi_0, vec3<f32>(params_0.gx_0, params_0.gy_0, params_0.gz_0));
    var t_13 : vec3<f32> = rotate_0(qi_0, loads_0[_S547 + u32(1)].xyz);
    var _S548 : u32 = lp_f_0(k_43);
    lp_0[_S548] = vec4<f32>(f_11, 0.0f);
    lp_0[_S548 + u32(1)] = vec4<f32>(t_13, 0.0f);
    var _S549 : vec3<f32> = t_13 + cross(c0_3.xyz - frames_0[u32(2) * slot_23].xyz, f_11);
    var at_23 : u32 = a_lp_0(slot_23);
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
        var _S550 : u32 = u32(2) * a_12;
        add64w_0(at_23 + _S550, f_11[a_12], params_0.lp_scale_0);
        add64w_0(at_23 + u32(6) + _S550, _S549[a_12], params_0.lp_scale_0);
        a_12 = a_12 + u32(1);
    }
    var _S551 : u32 = atomicMin(&(atom_0[at_23 + u32(12)]), k_43);
    if(((info_0[k_43] & (u32(1)))) != u32(0))
    {
        atomicStore(&(atom_0[at_23 + u32(13)]), u32(1));
    }
    return;
}

fn adj_bond_0( at_24 : u32) -> u32
{
    return (bitcast<u32>((ext_0[params_0.ext_adj_0 + at_24 / u32(4)][at_24 % u32(4)])));
}

fn lp_intact_0( k_44 : u32) -> u32
{
    var range_0 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * k_44];
    var _S552 : u32 = (bitcast<u32>((range_0.x)));
    var _S553 : u32 = (bitcast<u32>((range_0.y)));
    var e_5 : u32 = u32(0);
    var intact_0 : u32 = u32(0);
    loop
    {
        if(e_5 < _S553)
        {
        }
        else
        {
            break;
        }
        var _S554 : u32;
        if(work_0[w_alive_0() + adj_bond_0(_S552 + e_5)] != u32(0))
        {
            _S554 = u32(1);
        }
        else
        {
            _S554 = u32(0);
        }
        var intact_1 : u32 = intact_0 + _S554;
        e_5 = e_5 + u32(1);
        intact_0 = intact_1;
    }
    return intact_0;
}

fn lp_swings_0( k_45 : u32) -> bool
{
    return (lp_0[u32(22) * k_45 + u32(4)].w) < 0.0f;
}

fn lp_settled_0( k_46 : u32) -> u32
{
    var _S555 : i32;
    if(lp_swings_0(k_46))
    {
        _S555 = i32(0);
    }
    else
    {
        _S555 = i32(2);
    }
    return u32(_S555);
}

fn st_x_0( k_47 : u32,  state_1 : u32,  copy_0 : u32) -> u32
{
    return u32(22) * k_47 + state_1 + u32(2) * copy_0;
}

fn st_d_0( k_48 : u32,  state_2 : u32) -> u32
{
    return u32(22) * k_48 + state_2 + u32(4);
}

fn lp_d_0( k_49 : u32) -> u32
{
    return st_d_0(k_49, u32(0));
}

fn read64w3_0( at_25 : u32,  scale_3 : f32) -> vec3<f32>
{
    var _S556 : f32 = read64_0(at_25, scale_3);
    var _S557 : f32 = read64_0(at_25 + u32(2), scale_3);
    var _S558 : f32 = read64_0(at_25 + u32(4), scale_3);
    return vec3<f32>(_S556, _S557, _S558);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_relief(@builtin(global_invocation_id) id_41 : vec3<u32>)
{
    var k_50 : u32 = id_41.x;
    if(k_50 >= (params_0.chunk_count_0))
    {
        return;
    }
    var slot_24 : u32 = body_of_0(k_50);
    var at_26 : u32 = a_lp_0(slot_24);
    var _S559 : u32 = atomicLoad(&(atom_0[at_26 + u32(13)]));
    var b_68 : u32 = u32(7) * slot_24;
    var inv_mass_6 : f32 = bodies_0[b_68].w;
    var _S560 : bool = !(_S559 != u32(0));
    var floats_0 : bool;
    if(_S560)
    {
        floats_0 = inv_mass_6 > 0.0f;
    }
    else
    {
        floats_0 = false;
    }
    if(floats_0)
    {
        floats_0 = (params_0.lp_c1_0) > 0.0f;
    }
    else
    {
        floats_0 = false;
    }
    var fixed_1 : bool;
    if(((info_0[k_50] & (u32(1)))) != u32(0))
    {
        fixed_1 = true;
    }
    else
    {
        if(floats_0)
        {
            fixed_1 = (lp_intact_0(k_50)) == u32(0);
        }
        else
        {
            if(_S560)
            {
                var _S561 : u32 = atomicLoad(&(atom_0[at_26 + u32(12)]));
                fixed_1 = _S561 == k_50;
            }
            else
            {
                fixed_1 = false;
            }
        }
    }
    if(floats_0 == (lp_swings_0(k_50)))
    {
        var _S562 : u32 = st_x_0(k_50, u32(0), lp_settled_0(k_50));
        var x1_0 : vec3<f32> = lp_0[_S562 + u32(1)].xyz;
        var _S563 : u32 = st_x_0(k_50, u32(0), u32(0));
        var _S564 : vec4<f32> = vec4<f32>(lp_0[_S562].xyz, 0.0f);
        lp_0[_S563] = _S564;
        var _S565 : vec4<f32> = vec4<f32>(x1_0, 0.0f);
        lp_0[_S563 + u32(1)] = _S565;
        var _S566 : u32 = lp_d_0(k_50);
        var _S567 : vec4<f32>;
        if(floats_0)
        {
            _S567 = _S564;
        }
        else
        {
            _S567 = vec4<f32>(0.0f, 0.0f, 0.0f, -1.0f);
        }
        lp_0[_S566] = _S567;
        if(floats_0)
        {
            _S567 = _S565;
        }
        else
        {
            _S567 = vec4<f32>(0.0f);
        }
        lp_0[_S566 + u32(1)] = _S567;
    }
    var _S568 : u32 = lp_f_0(k_50);
    var f_12 : vec4<f32> = lp_0[_S568];
    var _S569 : u32 = _S568 + u32(1);
    var t_14 : vec4<f32> = lp_0[_S569];
    if(_S560)
    {
        floats_0 = inv_mass_6 > 0.0f;
    }
    else
    {
        floats_0 = false;
    }
    if(floats_0)
    {
        var force_3 : vec3<f32> = read64w3_0(at_26, params_0.lp_scale_0);
        var moment_0 : vec3<f32> = read64w3_0(at_26 + u32(6), params_0.lp_scale_0);
        var _S570 : u32 = u32(2) * slot_24;
        var p_20 : Quat_0 = quat_of_0(frames_0[_S570 + u32(1)]);
        var alpha_0 : vec3<f32> = rotate_0(p_20, bodies_0[b_68 + u32(2)].xyz * rotate_0(conj_0(p_20), moment_0));
        var _S571 : u32 = u32(4) * k_50;
        var c0_4 : vec4<f32> = chunks_0[_S571];
        var c1_2 : vec4<f32> = chunks_0[_S571 + u32(1)];
        var c2_3 : vec4<f32> = chunks_0[_S571 + u32(2)];
        var _S572 : vec3<f32> = f_12.xyz - vec3<f32>(c0_4.w) * (force_3 * vec3<f32>(inv_mass_6) + cross(alpha_0, c0_4.xyz - frames_0[_S570].xyz));
        f_12.x = _S572.x;
        f_12.y = _S572.y;
        f_12.z = _S572.z;
        var _S573 : f32 = alpha_0.x;
        var _S574 : f32 = c1_2.w;
        var _S575 : f32 = alpha_0.y;
        var _S576 : f32 = c2_3.x;
        var _S577 : f32 = alpha_0.z;
        var _S578 : f32 = c2_3.y;
        var _S579 : vec3<f32> = t_14.xyz - vec3<f32>(c1_2.x * _S573 + _S574 * _S575 + _S576 * _S577, _S574 * _S573 + c1_2.y * _S575 + _S578 * _S577, _S576 * _S573 + _S578 * _S575 + c1_2.z * _S577);
        t_14.x = _S579.x;
        t_14.y = _S579.y;
        t_14.z = _S579.z;
    }
    var _S580 : f32;
    if(fixed_1)
    {
        _S580 = 1.0f;
    }
    else
    {
        _S580 = 0.0f;
    }
    f_12[i32(3)] = _S580;
    lp_0[_S568] = f_12;
    lp_0[_S569] = t_14;
    return;
}

fn lp_l_0( k_51 : u32) -> u32
{
    return u32(22) * k_51 + u32(8);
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
    var b_69 : LpBond_0;
    b_69.centroid_0 = ext_0[o_9].xyz;
    var _S581 : vec3<f32> = ext_0[o_9 + u32(1)].xyz;
    b_69.n_6 = _S581;
    var _S582 : vec3<f32> = ext_0[o_9 + u32(2)].xyz;
    b_69.t1_2 = _S582;
    b_69.t2_0 = cross(_S581, _S582);
    b_69.law_0.geom0_0 = ext_0[o_9 + u32(3)];
    b_69.law_0.geom1_0 = ext_0[o_9 + u32(4)];
    b_69.law_0.stiff0_0 = ext_0[o_9 + u32(5)];
    b_69.law_0.stiff1_0 = ext_0[o_9 + u32(6)];
    b_69.law_0.rebar0_0 = ext_0[o_9 + u32(7)];
    b_69.law_0.rebar1_0 = ext_0[o_9 + u32(8)];
    b_69.law_0.ids_3 = (bitcast<vec4<u32>>((ext_0[o_9 + u32(9)])));
    return b_69;
}

fn tri_0( i_20 : u32,  j_8 : u32) -> u32
{
    return i_20 * (i_20 + u32(1)) / u32(2) + j_8;
}

fn lp_factor_shifted_0( k_52 : u32,  d_26 : array<array<f32, i32(6)>, i32(6)>,  intact_2 : u32) -> bool
{
    var j2_0 : u32;
    var s_13 : f32;
    var s_14 : f32;
    var _S583 : f32 = max(d_26[i32(0)][i32(0)], max(d_26[i32(1)][i32(1)], d_26[i32(2)][i32(2)]));
    var _S584 : f32 = max(d_26[i32(3)][i32(3)], max(d_26[i32(4)][i32(4)], d_26[i32(5)][i32(5)]));
    var ok_0 : bool;
    if(!(_S583 > 0.0f))
    {
        ok_0 = true;
    }
    else
    {
        ok_0 = !(_S584 > 0.0f);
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
                var _S585 : u32 = i2_0;
                var _S586 : u32 = j2_0;
                var _S587 : bool = i2_0 == j2_0;
                if(_S587)
                {
                    if(i2_0 < u32(3))
                    {
                        s_13 = _S583;
                    }
                    else
                    {
                        s_13 = _S584;
                    }
                    s_13 = d_26[_S585][_S586] + shift_0 * s_13;
                }
                else
                {
                    s_13 = d_26[_S585][_S586];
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
                if(_S587)
                {
                    var _S588 : bool;
                    if(ok_1)
                    {
                        _S588 = s_14 > 0.0f;
                    }
                    else
                    {
                        _S588 = false;
                    }
                    l_1[tri_0(i2_0, i2_0)] = sqrt(max(s_14, 1.00000000317107685e-30f));
                    ok_1 = _S588;
                }
                else
                {
                    l_1[tri_0(i2_0, j2_0)] = s_14 / l_1[tri_0(j2_0, j2_0)];
                }
                j2_0 = j2_0 + u32(1);
            }
            var _S589 : u32 = i2_0 + u32(1);
            ok_0 = ok_1;
            i2_0 = _S589;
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
                var _S590 : u32 = u32(4) * j2_0;
                var _S591 : f32 = l_1[_S590];
                var _S592 : u32 = _S590 + u32(1);
                if(_S592 < u32(21))
                {
                    shift_0 = l_1[_S592];
                }
                else
                {
                    shift_0 = 0.0f;
                }
                var _S593 : u32 = _S590 + u32(2);
                if(_S593 < u32(21))
                {
                    s_13 = l_1[_S593];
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
                    s_14 = l_1[_S590 + u32(3)];
                }
                lp_0[lp_l_0(k_52) + j2_0] = vec4<f32>(_S591, shift_0, s_13, s_14);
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

fn lp_factor_0( k_53 : u32) -> bool
{
    var q_39 : u32;
    var a_13 : u32;
    var p2_0 : u32;
    var q2_0 : u32;
    var a2_0 : u32;
    var s_16 : f32;
    var intact_3 : u32 = lp_intact_0(k_53);
    var _S594 : u32 = lp_l_0(k_53);
    var _S595 : u32 = intact_3 + u32(1);
    if((bitcast<u32>((lp_0[_S594 + u32(5)].w))) == _S595)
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
        q_39 = u32(0);
        loop
        {
            if(q_39 < u32(6))
            {
            }
            else
            {
                break;
            }
            d_27[p_21][q_39] = 0.0f;
            q_39 = q_39 + u32(1);
        }
        p_21 = p_21 + u32(1);
    }
    var _S596 : u32 = u32(4) * k_53;
    var range_1 : vec4<f32> = ext_0[params_0.ext_chunks_0 + _S596];
    var _S597 : u32 = (bitcast<u32>((range_1.x)));
    var _S598 : u32 = (bitcast<u32>((range_1.y)));
    q_39 = u32(0);
    loop
    {
        if(q_39 < _S598)
        {
        }
        else
        {
            break;
        }
        var i_21 : u32 = adj_bond_0(_S597 + q_39);
        if(work_0[w_alive_0() + i_21] == u32(0))
        {
            q_39 = q_39 + u32(1);
            continue;
        }
        var b_70 : LpBond_0 = lp_bond_0(i_21);
        var _S599 : vec3<f32> = b_70.centroid_0 - chunks_0[_S596].xyz;
        var _S600 : f32 = b_70.law_0.stiff0_0.y;
        var _S601 : array<f32, i32(6)> = array<f32, i32(6)>( _S600, _S600, b_70.law_0.stiff0_0.x, b_70.law_0.stiff0_0.z, b_70.law_0.stiff0_0.w, b_70.law_0.stiff1_0.x );
        var _S602 : array<vec3<f32>, i32(3)> = array<vec3<f32>, i32(3)>( b_70.t1_2, b_70.t2_0, b_70.n_6 );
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
            var c_25 : vec3<f32> = cross(_S599, _S602[a_13]);
            var _S603 : f32 = _S602[a_13].x;
            j_9[a_13][i32(0)] = _S603;
            var _S604 : f32 = _S602[a_13].y;
            j_9[a_13][i32(1)] = _S604;
            var _S605 : f32 = _S602[a_13].z;
            j_9[a_13][i32(2)] = _S605;
            j_9[a_13][i32(3)] = c_25.x;
            j_9[a_13][i32(4)] = c_25.y;
            j_9[a_13][i32(5)] = c_25.z;
            j_9[u32(3) + a_13][i32(0)] = 0.0f;
            j_9[u32(3) + a_13][i32(1)] = 0.0f;
            j_9[u32(3) + a_13][i32(2)] = 0.0f;
            j_9[u32(3) + a_13][i32(3)] = _S603;
            j_9[u32(3) + a_13][i32(4)] = _S604;
            j_9[u32(3) + a_13][i32(5)] = _S605;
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
                    var s_17 : f32 = s_16 + j_9[a2_0][p2_0] * _S601[a2_0] * j_9[a2_0][q2_0];
                    a2_0 = a2_0 + u32(1);
                    s_16 = s_17;
                }
                d_27[p2_0][q2_0] = d_27[p2_0][q2_0] + s_16;
                q2_0 = q2_0 + u32(1);
            }
            p2_0 = p2_0 + u32(1);
        }
        q_39 = q_39 + u32(1);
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
                var _S606 : bool;
                if(ok_3)
                {
                    _S606 = s_16 > 0.0f;
                }
                else
                {
                    _S606 = false;
                }
                l_2[tri_0(p2_0, p2_0)] = sqrt(max(s_16, 1.00000000317107685e-30f));
                ok_3 = _S606;
            }
            else
            {
                l_2[tri_0(p2_0, q2_0)] = s_16 / l_2[tri_0(q2_0, q2_0)];
            }
            q2_0 = q2_0 + u32(1);
        }
        var _S607 : u32 = p2_0 + u32(1);
        ok_2 = ok_3;
        p2_0 = _S607;
    }
    if(!ok_2)
    {
        var _S608 : bool = lp_factor_shifted_0(k_53, d_27, intact_3);
        return _S608;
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
        var _S609 : u32 = u32(4) * q2_0;
        var _S610 : f32 = l_2[_S609];
        var _S611 : u32 = _S609 + u32(1);
        if(_S611 < u32(21))
        {
            s_16 = l_2[_S611];
        }
        else
        {
            s_16 = 0.0f;
        }
        var _S612 : u32 = _S609 + u32(2);
        var _S613 : f32;
        if(_S612 < u32(21))
        {
            _S613 = l_2[_S612];
        }
        else
        {
            _S613 = 0.0f;
        }
        var _S614 : f32;
        if(q2_0 == u32(5))
        {
            _S614 = (bitcast<f32>((_S595)));
        }
        else
        {
            _S614 = l_2[_S609 + u32(3)];
        }
        lp_0[_S594 + q2_0] = vec4<f32>(_S610, s_16, _S613, _S614);
        q2_0 = q2_0 + u32(1);
    }
    return true;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_block(@builtin(global_invocation_id) id_42 : vec3<u32>)
{
    var k_54 : u32 = id_42.x;
    var _S615 : bool;
    if(k_54 >= (params_0.chunk_count_0))
    {
        _S615 = true;
    }
    else
    {
        _S615 = (lp_0[lp_f_0(k_54)].w) != 0.0f;
    }
    if(_S615)
    {
        return;
    }
    var _S616 : bool = lp_factor_0(k_54);
    if(!_S616)
    {
        lp_0[lp_f_0(k_54)][i32(3)] = 1.0f;
        var _S617 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(64));
    }
    return;
}

fn lp_side_0( i_22 : u32) -> vec4<f32>
{
    return ext_0[params_0.ext_sides_0 + i_22];
}

struct LpStep_0
{
     r_lin_0 : vec3<f32>,
     r_ang_0 : vec3<f32>,
     z_lin_0 : vec3<f32>,
     z_ang_0 : vec3<f32>,
     held_0 : bool,
};

fn st_step_0( k_55 : u32,  state_3 : u32,  from_2 : u32) -> LpStep_0
{
    var ka_0 : u32;
    var kb_0 : u32;
    var s_19 : f32;
    var out_step_0 : LpStep_0;
    var _S618 : vec3<f32> = vec3<f32>(0.0f);
    out_step_0.r_lin_0 = _S618;
    out_step_0.r_ang_0 = _S618;
    out_step_0.z_lin_0 = _S618;
    out_step_0.z_ang_0 = _S618;
    var _S619 : u32 = st_f_0(k_55, state_3);
    var f_13 : vec4<f32> = lp_0[_S619];
    var _S620 : bool = (lp_0[_S619].w) != 0.0f;
    out_step_0.held_0 = _S620;
    if(_S620)
    {
        return out_step_0;
    }
    var _S621 : f32 = f_13.y;
    var _S622 : f32 = f_13.z;
    var r_25 : array<f32, i32(6)>;
    r_25[i32(0)] = f_13.x;
    r_25[i32(1)] = _S621;
    r_25[i32(2)] = _S622;
    r_25[i32(3)] = 0.0f;
    r_25[i32(4)] = 0.0f;
    r_25[i32(5)] = 0.0f;
    var t_15 : vec3<f32> = lp_0[_S619 + u32(1)].xyz;
    r_25[i32(3)] = t_15.x;
    r_25[i32(4)] = t_15.y;
    r_25[i32(5)] = t_15.z;
    var range_2 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * k_55];
    var _S623 : u32 = (bitcast<u32>((range_2.x)));
    var _S624 : u32 = (bitcast<u32>((range_2.y)));
    var e_6 : u32 = u32(0);
    loop
    {
        if(e_6 < _S624)
        {
        }
        else
        {
            break;
        }
        var _S625 : u32 = u32(5) * (_S623 + e_6);
        var s0_4 : vec4<f32> = lp_side_0(_S625);
        if(work_0[w_alive_0() + (bitcast<u32>((s0_4.w)))] == u32(0))
        {
            e_6 = e_6 + u32(1);
            continue;
        }
        var s1_5 : vec4<f32> = lp_side_0(_S625 + u32(1));
        var s2_0 : vec4<f32> = lp_side_0(_S625 + u32(2));
        var s3_0 : vec4<f32> = lp_side_0(_S625 + u32(3));
        var s4_0 : vec4<f32> = lp_side_0(_S625 + u32(4));
        var first_side_0 : bool = (s4_0.w) != 0.0f;
        if(first_side_0)
        {
            ka_0 = k_55;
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
            kb_0 = k_55;
        }
        var ra_1 : vec3<f32> = s0_4.xyz;
        var rb_1 : vec3<f32> = s1_5.xyz;
        var t1_3 : vec3<f32> = s2_0.xyz;
        var n_7 : vec3<f32> = s3_0.xyz;
        var t2_1 : vec3<f32> = cross(n_7, t1_3);
        var _S626 : u32 = st_x_0(ka_0, state_3, from_2);
        var _S627 : u32 = st_x_0(kb_0, state_3, from_2);
        var _S628 : vec3<f32> = lp_0[_S627 + u32(1)].xyz;
        var _S629 : vec3<f32> = lp_0[_S626 + u32(1)].xyz;
        var delta_0 : vec3<f32> = lp_0[_S627].xyz + cross(_S628, rb_1) - (lp_0[_S626].xyz + cross(_S629, ra_1));
        var phi_0 : vec3<f32> = _S628 - _S629;
        var _S630 : f32 = s2_0.w;
        var fb_0 : vec3<f32> = t1_3 * vec3<f32>((_S630 * dot(delta_0, t1_3))) + t2_1 * vec3<f32>((_S630 * dot(delta_0, t2_1))) + n_7 * vec3<f32>((s3_0.w * dot(delta_0, n_7)));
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
        var _S631 : vec3<f32>;
        if(first_side_0)
        {
            _S631 = mb_0;
        }
        else
        {
            _S631 = (vec3<f32>(0) - mb_0);
        }
        var lm_0 : vec3<f32> = _S631 + cross(arm_0, lf_0);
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
        var v_15 : vec4<f32> = lp_0[lp_l_0(k_55) + kb_0];
        var _S632 : u32 = u32(4) * kb_0;
        l_3[_S632] = lp_0[lp_l_0(k_55) + kb_0].x;
        var _S633 : u32 = _S632 + u32(1);
        if(_S633 < u32(21))
        {
            l_3[_S633] = v_15.y;
        }
        var _S634 : u32 = _S632 + u32(2);
        if(_S634 < u32(21))
        {
            l_3[_S634] = v_15.z;
        }
        var _S635 : u32 = _S632 + u32(3);
        if(_S635 < u32(21))
        {
            l_3[_S635] = v_15.w;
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
        var _S636 : u32 = u32(i3_0);
        z_4[i3_0] = s_19 / l_3[tri_0(_S636, _S636)];
        i3_0 = i3_0 - i32(1);
    }
    out_step_0.r_lin_0 = vec3<f32>(r_25[i32(0)], r_25[i32(1)], r_25[i32(2)]);
    out_step_0.r_ang_0 = vec3<f32>(r_25[i32(3)], r_25[i32(4)], r_25[i32(5)]);
    out_step_0.z_lin_0 = vec3<f32>(z_4[i32(0)], z_4[i32(1)], z_4[i32(2)]);
    out_step_0.z_ang_0 = vec3<f32>(z_4[i32(3)], z_4[i32(4)], z_4[i32(5)]);
    return out_step_0;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_along(@builtin(global_invocation_id) id_43 : vec3<u32>)
{
    var k_56 : u32 = id_43.x;
    if(k_56 >= (params_0.chunk_count_0))
    {
        return;
    }
    var _S637 : u32 = st_d_0(k_56, u32(0));
    var x0_0 : vec4<f32> = lp_0[_S637];
    var _S638 : bool;
    if((lp_0[_S637].w) <= 0.0f)
    {
        _S638 = true;
    }
    else
    {
        _S638 = (lp_0[st_f_0(k_56, u32(0))].w) != 0.0f;
    }
    if(_S638)
    {
        return;
    }
    var s_22 : LpStep_0 = st_step_0(k_56, u32(0), u32(0));
    var _S639 : u32 = st_x_0(k_56, u32(0), u32(0));
    var _S640 : vec3<f32> = vec3<f32>(0.5f);
    add64w_0(a_lp_0(body_of_0(k_56)) + u32(14), clamp(dot(s_22.r_lin_0, lp_0[_S639].xyz + _S640 * s_22.z_lin_0 - x0_0.xyz) + dot(s_22.r_ang_0, lp_0[_S639 + u32(1)].xyz + _S640 * s_22.z_ang_0 - lp_0[_S637 + u32(1)].xyz), -1000.0f, 1000.0f), 6.8719476736e+10f);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_restart(@builtin(global_invocation_id) id_44 : vec3<u32>)
{
    var k_57 : u32 = id_44.x;
    var _S641 : bool;
    if(k_57 >= (params_0.chunk_count_0))
    {
        _S641 = true;
    }
    else
    {
        _S641 = lp_swings_0(k_57);
    }
    if(_S641)
    {
        return;
    }
    var _S642 : u32 = atomicLoad(&(atom_0[a_lp_0(body_of_0(k_57)) + u32(15)]));
    if(((_S642 & (u32(2147483648)))) != u32(0))
    {
        lp_0[st_d_0(k_57, u32(0))][i32(3)] = 0.0f;
    }
    return;
}

fn st_sweep_0( k_58 : u32,  state_4 : u32,  from_3 : u32,  c1_3 : f32,  c2_4 : f32)
{
    var to_1 : u32 = u32(1) - from_3;
    var _S643 : u32 = st_x_0(k_58, state_4, from_3);
    var x0_1 : vec4<f32> = lp_0[_S643];
    var x1_1 : vec4<f32> = lp_0[_S643 + u32(1)];
    var _S644 : u32 = st_d_0(k_58, state_4);
    var d0_0 : vec4<f32> = lp_0[_S644];
    var s_23 : LpStep_0 = st_step_0(k_58, state_4, from_3);
    if(s_23.held_0)
    {
        var _S645 : u32 = st_x_0(k_58, state_4, to_1);
        lp_0[_S645] = x0_1;
        lp_0[_S645 + u32(1)] = x1_1;
        lp_0[_S644] = vec4<f32>(0.0f, 0.0f, 0.0f, d0_0.w);
        lp_0[_S644 + u32(1)] = vec4<f32>(0.0f);
        return;
    }
    var _S646 : u32 = _S644 + u32(1);
    var d1_0 : vec4<f32> = lp_0[_S646];
    var _S647 : vec3<f32> = vec3<f32>(c1_3);
    var _S648 : vec3<f32> = vec3<f32>(c2_4);
    var _S649 : vec3<f32> = _S647 * d0_0.xyz + _S648 * s_23.z_lin_0;
    d0_0.x = _S649.x;
    d0_0.y = _S649.y;
    d0_0.z = _S649.z;
    var _S650 : vec3<f32> = _S647 * lp_0[_S646].xyz + _S648 * s_23.z_ang_0;
    d1_0.x = _S650.x;
    d1_0.y = _S650.y;
    d1_0.z = _S650.z;
    lp_0[_S644] = d0_0;
    lp_0[_S646] = d1_0;
    var _S651 : u32 = st_x_0(k_58, state_4, to_1);
    lp_0[_S651] = vec4<f32>(x0_1.xyz + d0_0.xyz, 0.0f);
    lp_0[_S651 + u32(1)] = vec4<f32>(x1_1.xyz + d1_0.xyz, 0.0f);
    return;
}

fn lp_sweep_0( k_59 : u32,  from_4 : u32)
{
    if(lp_swings_0(k_59))
    {
        st_sweep_0(k_59, u32(0), from_4, abs(params_0.lp_c1_0), params_0.lp_c2_0);
        return;
    }
    var to_2 : u32 = u32(1) - from_4;
    var _S652 : u32 = st_x_0(k_59, u32(0), from_4);
    var y0_0 : vec4<f32> = lp_0[_S652];
    var y1_0 : vec4<f32> = lp_0[_S652 + u32(1)];
    var s_24 : LpStep_0 = st_step_0(k_59, u32(0), from_4);
    if(s_24.held_0)
    {
        var _S653 : u32 = st_x_0(k_59, u32(0), to_2);
        lp_0[_S653] = y0_0;
        lp_0[_S653 + u32(1)] = y1_0;
        var _S654 : u32 = st_d_0(k_59, u32(0));
        lp_0[_S654] = vec4<f32>(y0_0.xyz, 0.0f);
        lp_0[_S654 + u32(1)] = y1_0;
        return;
    }
    var _S655 : u32 = st_d_0(k_59, u32(0));
    var x0_2 : vec4<f32> = lp_0[_S655];
    var _S656 : u32 = _S655 + u32(1);
    var x1_2 : vec4<f32> = lp_0[_S656];
    var count_2 : f32 = lp_0[_S655].w;
    var _S657 : f32 = count_2 + 3.0f;
    var _S658 : vec3<f32> = y0_0.xyz;
    var _S659 : vec3<f32> = vec3<f32>(0.5f);
    var n0_0 : vec3<f32> = _S658 + _S659 * s_24.z_lin_0;
    var _S660 : vec3<f32> = y1_0.xyz;
    var n1_0 : vec3<f32> = _S660 + _S659 * s_24.z_ang_0;
    var _S661 : vec3<f32> = vec3<f32>((count_2 / _S657));
    var _S662 : vec3<f32> = vec3<f32>(((count_2 + 2.0f) / _S657));
    var _S663 : vec3<f32> = n0_0 + _S661 * (n0_0 - lp_0[_S655].xyz) + _S662 * (n0_0 - _S658);
    x0_2.x = _S663.x;
    x0_2.y = _S663.y;
    x0_2.z = _S663.z;
    var _S664 : vec3<f32> = n1_0 + _S661 * (n1_0 - lp_0[_S656].xyz) + _S662 * (n1_0 - _S660);
    x1_2.x = _S664.x;
    x1_2.y = _S664.y;
    x1_2.z = _S664.z;
    var _S665 : u32 = st_x_0(k_59, u32(0), to_2);
    lp_0[_S665] = vec4<f32>(x0_2.xyz, 0.0f);
    lp_0[_S665 + u32(1)] = vec4<f32>(x1_2.xyz, 0.0f);
    lp_0[_S655] = vec4<f32>(n0_0, min(count_2 + 1.0f, 2.62144e+05f));
    lp_0[_S656] = vec4<f32>(n1_0, 0.0f);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_sweep_even(@builtin(global_invocation_id) id_45 : vec3<u32>)
{
    var _S666 : u32 = id_45.x;
    if(_S666 < (params_0.chunk_count_0))
    {
        lp_sweep_0(_S666, u32(0));
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_sweep_odd(@builtin(global_invocation_id) id_46 : vec3<u32>)
{
    var _S667 : u32 = id_46.x;
    if(_S667 < (params_0.chunk_count_0))
    {
        lp_sweep_0(_S667, u32(1));
    }
    return;
}

fn st_force_0( b_71 : LpBond_0,  ka_1 : u32,  kb_1 : u32,  state_5 : u32,  c_26 : u32,  q_lin_0 : ptr<function, vec3<f32>>,  q_ang_0 : ptr<function, vec3<f32>>)
{
    var _S668 : u32 = st_x_0(ka_1, state_5, c_26);
    var _S669 : u32 = st_x_0(kb_1, state_5, c_26);
    var _S670 : vec3<f32> = lp_0[_S669 + u32(1)].xyz;
    var _S671 : vec3<f32> = lp_0[_S668 + u32(1)].xyz;
    var delta_1 : vec3<f32> = lp_0[_S669].xyz + cross(_S670, b_71.centroid_0 - chunks_0[u32(4) * kb_1].xyz) - (lp_0[_S668].xyz + cross(_S671, b_71.centroid_0 - chunks_0[u32(4) * ka_1].xyz));
    var phi_1 : vec3<f32> = _S670 - _S671;
    var kt_0 : f32 = b_71.law_0.stiff1_0.x;
    var _S672 : f32 = b_71.law_0.stiff0_0.y;
    (*q_lin_0) = vec3<f32>(_S672 * dot(delta_1, b_71.t1_2), _S672 * dot(delta_1, b_71.t2_0), b_71.law_0.stiff0_0.x * dot(delta_1, b_71.n_6));
    (*q_ang_0) = vec3<f32>(b_71.law_0.stiff0_0.z * dot(phi_1, b_71.t1_2), b_71.law_0.stiff0_0.w * dot(phi_1, b_71.t2_0), kt_0 * dot(phi_1, b_71.n_6));
    return;
}

fn st_force_1( b_72 : LpBond_0,  ka_2 : u32,  kb_2 : u32,  state_6 : u32,  c_27 : u32,  q_lin_1 : ptr<function, vec3<f32>>,  q_ang_1 : ptr<function, vec3<f32>>)
{
    var _S673 : u32 = st_x_0(ka_2, state_6, c_27);
    var _S674 : u32 = st_x_0(kb_2, state_6, c_27);
    var _S675 : vec3<f32> = lp_0[_S674 + u32(1)].xyz;
    var _S676 : vec3<f32> = lp_0[_S673 + u32(1)].xyz;
    var delta_2 : vec3<f32> = lp_0[_S674].xyz + cross(_S675, b_72.centroid_0 - chunks_0[u32(4) * kb_2].xyz) - (lp_0[_S673].xyz + cross(_S676, b_72.centroid_0 - chunks_0[u32(4) * ka_2].xyz));
    var phi_2 : vec3<f32> = _S675 - _S676;
    var kt_1 : f32 = b_72.law_0.stiff1_0.x;
    var _S677 : f32 = b_72.law_0.stiff0_0.y;
    (*q_lin_1) = vec3<f32>(_S677 * dot(delta_2, b_72.t1_2), _S677 * dot(delta_2, b_72.t2_0), b_72.law_0.stiff0_0.x * dot(delta_2, b_72.n_6));
    (*q_ang_1) = vec3<f32>(b_72.law_0.stiff0_0.z * dot(phi_2, b_72.t1_2), b_72.law_0.stiff0_0.w * dot(phi_2, b_72.t2_0), kt_1 * dot(phi_2, b_72.n_6));
    return;
}

fn st_force_2( b_73 : LpBond_0,  ka_3 : u32,  kb_3 : u32,  state_7 : u32,  c_28 : u32,  q_lin_2 : ptr<function, vec3<f32>>,  q_ang_2 : ptr<function, vec3<f32>>)
{
    var _S678 : u32 = st_x_0(ka_3, state_7, c_28);
    var _S679 : u32 = st_x_0(kb_3, state_7, c_28);
    var _S680 : vec3<f32> = lp_0[_S679 + u32(1)].xyz;
    var _S681 : vec3<f32> = lp_0[_S678 + u32(1)].xyz;
    var delta_3 : vec3<f32> = lp_0[_S679].xyz + cross(_S680, b_73.centroid_0 - chunks_0[u32(4) * kb_3].xyz) - (lp_0[_S678].xyz + cross(_S681, b_73.centroid_0 - chunks_0[u32(4) * ka_3].xyz));
    var phi_3 : vec3<f32> = _S680 - _S681;
    var kt_2 : f32 = b_73.law_0.stiff1_0.x;
    var _S682 : f32 = b_73.law_0.stiff0_0.y;
    (*q_lin_2) = vec3<f32>(_S682 * dot(delta_3, b_73.t1_2), _S682 * dot(delta_3, b_73.t2_0), b_73.law_0.stiff0_0.x * dot(delta_3, b_73.n_6));
    (*q_ang_2) = vec3<f32>(b_73.law_0.stiff0_0.z * dot(phi_3, b_73.t1_2), b_73.law_0.stiff0_0.w * dot(phi_3, b_73.t2_0), kt_2 * dot(phi_3, b_73.n_6));
    return;
}

fn st_force_3( b_74 : LpBond_0,  ka_4 : u32,  kb_4 : u32,  state_8 : u32,  c_29 : u32,  q_lin_3 : ptr<function, vec3<f32>>,  q_ang_3 : ptr<function, vec3<f32>>)
{
    var _S683 : u32 = st_x_0(ka_4, state_8, c_29);
    var _S684 : u32 = st_x_0(kb_4, state_8, c_29);
    var _S685 : vec3<f32> = lp_0[_S684 + u32(1)].xyz;
    var _S686 : vec3<f32> = lp_0[_S683 + u32(1)].xyz;
    var delta_4 : vec3<f32> = lp_0[_S684].xyz + cross(_S685, b_74.centroid_0 - chunks_0[u32(4) * kb_4].xyz) - (lp_0[_S683].xyz + cross(_S686, b_74.centroid_0 - chunks_0[u32(4) * ka_4].xyz));
    var phi_4 : vec3<f32> = _S685 - _S686;
    var kt_3 : f32 = b_74.law_0.stiff1_0.x;
    var _S687 : f32 = b_74.law_0.stiff0_0.y;
    (*q_lin_3) = vec3<f32>(_S687 * dot(delta_4, b_74.t1_2), _S687 * dot(delta_4, b_74.t2_0), b_74.law_0.stiff0_0.x * dot(delta_4, b_74.n_6));
    (*q_ang_3) = vec3<f32>(b_74.law_0.stiff0_0.z * dot(phi_4, b_74.t1_2), b_74.law_0.stiff0_0.w * dot(phi_4, b_74.t2_0), kt_3 * dot(phi_4, b_74.n_6));
    return;
}

fn st_force_4( b_75 : LpBond_0,  ka_5 : u32,  kb_5 : u32,  state_9 : u32,  c_30 : u32,  q_lin_4 : ptr<function, vec3<f32>>,  q_ang_4 : ptr<function, vec3<f32>>)
{
    var _S688 : u32 = st_x_0(ka_5, state_9, c_30);
    var _S689 : u32 = st_x_0(kb_5, state_9, c_30);
    var _S690 : vec3<f32> = lp_0[_S689 + u32(1)].xyz;
    var _S691 : vec3<f32> = lp_0[_S688 + u32(1)].xyz;
    var delta_5 : vec3<f32> = lp_0[_S689].xyz + cross(_S690, b_75.centroid_0 - chunks_0[u32(4) * kb_5].xyz) - (lp_0[_S688].xyz + cross(_S691, b_75.centroid_0 - chunks_0[u32(4) * ka_5].xyz));
    var phi_5 : vec3<f32> = _S690 - _S691;
    var kt_4 : f32 = b_75.law_0.stiff1_0.x;
    var _S692 : f32 = b_75.law_0.stiff0_0.y;
    (*q_lin_4) = vec3<f32>(_S692 * dot(delta_5, b_75.t1_2), _S692 * dot(delta_5, b_75.t2_0), b_75.law_0.stiff0_0.x * dot(delta_5, b_75.n_6));
    (*q_ang_4) = vec3<f32>(b_75.law_0.stiff0_0.z * dot(phi_5, b_75.t1_2), b_75.law_0.stiff0_0.w * dot(phi_5, b_75.t2_0), kt_4 * dot(phi_5, b_75.n_6));
    return;
}

fn lp_force_0( b_76 : LpBond_0,  ka_6 : u32,  kb_6 : u32,  q_lin_5 : ptr<function, vec3<f32>>,  q_ang_5 : ptr<function, vec3<f32>>)
{
    st_force_2(b_76, ka_6, kb_6, u32(0), lp_settled_0(ka_6), &((*q_lin_5)), &((*q_ang_5)));
    return;
}

fn lp_force_1( b_77 : LpBond_0,  ka_7 : u32,  kb_7 : u32,  q_lin_6 : ptr<function, vec3<f32>>,  q_ang_6 : ptr<function, vec3<f32>>)
{
    st_force_2(b_77, ka_7, kb_7, u32(0), lp_settled_0(ka_7), &((*q_lin_6)), &((*q_ang_6)));
    return;
}

fn lp_force_2( b_78 : LpBond_0,  ka_8 : u32,  kb_8 : u32,  q_lin_7 : ptr<function, vec3<f32>>,  q_ang_7 : ptr<function, vec3<f32>>)
{
    st_force_3(b_78, ka_8, kb_8, u32(0), lp_settled_0(ka_8), &((*q_lin_7)), &((*q_ang_7)));
    return;
}

fn lp_force_3( b_79 : LpBond_0,  ka_9 : u32,  kb_9 : u32,  q_lin_8 : ptr<function, vec3<f32>>,  q_ang_8 : ptr<function, vec3<f32>>)
{
    st_force_4(b_79, ka_9, kb_9, u32(0), lp_settled_0(ka_9), &((*q_lin_8)), &((*q_ang_8)));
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

fn stress_measures_0( b_80 : JointBond_0,  q_lin_9 : vec3<f32>,  q_ang_9 : vec3<f32>) -> Measures_0
{
    var area_0 : f32 = b_80.geom0_0.x;
    var _S693 : f32 = q_lin_9.z;
    var axial_0 : f32 = fdiv_0(_S693, area_0);
    var bending_0 : f32 = fdiv_0(abs(q_ang_9.x), b_80.geom1_0.x) + fdiv_0(abs(q_ang_9.y), b_80.geom1_0.y);
    var _S694 : f32 = q_lin_9.x;
    var _S695 : f32 = q_lin_9.y;
    var shear_1 : f32 = fdiv_0(fsqrt_0(_S694 * _S694 + _S695 * _S695), area_0) + fdiv_0(abs(q_ang_9.z), b_80.geom0_0.w);
    var m_3 : Measures_0;
    m_3.tension_0 = axial_0 + bending_0;
    m_3.shear_0 = shear_1;
    var _S696 : f32 = - axial_0;
    m_3.normal_compression_0 = max(_S696, 0.0f);
    m_3.compression_0 = _S696 + bending_0;
    m_3.compressive_force_0 = max(- _S693, 0.0f);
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

fn failure_indices_0( mat_1 : JointMaterial_0,  b_81 : JointBond_0,  m_5 : Measures_0,  multiplier_0 : f32) -> vec4<f32>
{
    var fc_2 : f32 = mat_1.strength_0.y * multiplier_0;
    var _S697 : f32 = min(mat_1.strength_0.z * multiplier_0 + mat_1.strength_0.w * m_5.normal_compression_0, mat_1.energy_0.x * multiplier_0);
    var idx_0 : vec4<f32>;
    idx_0[i32(0)] = max(fdiv_0(m_5.tension_0, mat_1.strength_0.x * multiplier_0), 0.0f);
    var _S698 : f32;
    if(_S697 > 0.0f)
    {
        _S698 = fdiv_0(m_5.shear_0, _S697);
    }
    else
    {
        _S698 = infinity_0();
    }
    idx_0[i32(1)] = _S698;
    idx_0[i32(2)] = max(fdiv_0(m_5.compression_0, fc_2), 0.0f);
    var _S699 : f32 = b_81.stiff1_0.y;
    if(_S699 > 0.0f)
    {
        _S698 = fdiv_0(m_5.compressive_force_0, _S699);
    }
    else
    {
        _S698 = 0.0f;
    }
    idx_0[i32(3)] = _S698;
    return idx_0;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_breaks(@builtin(global_invocation_id) id_47 : vec3<u32>)
{
    var i_23 : u32 = id_47.x;
    var _S700 : bool;
    if(i_23 >= (params_0.bond_count_0))
    {
        _S700 = true;
    }
    else
    {
        _S700 = work_0[w_alive_0() + i_23] == u32(0);
    }
    if(_S700)
    {
        return;
    }
    var bond_10 : vec4<u32> = bonds_0[i_23];
    var b_82 : LpBond_0 = lp_bond_0(i_23);
    var _S701 : u32 = bond_10.x;
    var q_lin_10 : vec3<f32>;
    var q_ang_10 : vec3<f32>;
    lp_force_3(b_82, _S701, bond_10.y, &(q_lin_10), &(q_ang_10));
    var idx_1 : vec4<f32> = failure_indices_0(lp_material_0(b_82.law_0.ids_3.x), b_82.law_0, stress_measures_0(b_82.law_0, q_lin_10, q_ang_10), b_82.law_0.geom1_0.w);
    var _S702 : f32 = max(max(idx_1.x, idx_1.y), max(idx_1.z, idx_1.w));
    var _S703 : u32 = a_counters_0();
    var _S704 : u32 = atomicMax(&(atom_0[_S703 + u32(15)]), (bitcast<u32>((max(_S702, 0.0f)))));
    if(_S702 >= 1.0f)
    {
        work_0[w_alive_0() + i_23] = u32(0);
        var _S705 : u32 = atomicOr(&(atom_0[a_dirty_0() + body_of_0(_S701)]), u32(1));
        var _S706 : u32 = atomicAdd(&(atom_0[_S703]), u32(1));
        var _S707 : u32 = atomicAdd(&(atom_0[_S703 + u32(1)]), u32(1));
        event_broken_0(i_23);
    }
    return;
}

fn lp_view_0( k_60 : u32) -> u32
{
    return u32(22) * params_0.chunk_count_0 + u32(7) * params_0.body_count_0 + k_60;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_view(@builtin(global_invocation_id) id_48 : vec3<u32>)
{
    var k_61 : u32 = id_48.x;
    if(k_61 >= (params_0.chunk_count_0))
    {
        return;
    }
    var range_3 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * k_61];
    var _S708 : u32 = (bitcast<u32>((range_3.x)));
    var _S709 : u32 = (bitcast<u32>((range_3.y)));
    var worst_0 : vec4<f32> = vec4<f32>(0.0f);
    var e_7 : u32 = u32(0);
    loop
    {
        if(e_7 < _S709)
        {
        }
        else
        {
            break;
        }
        var i_24 : u32 = (bitcast<u32>((lp_side_0(u32(5) * (_S708 + e_7)).w)));
        if(work_0[w_alive_0() + i_24] == u32(0))
        {
            e_7 = e_7 + u32(1);
            continue;
        }
        var bond_11 : vec4<u32> = bonds_0[i_24];
        var b_83 : LpBond_0 = lp_bond_0(i_24);
        var q_lin_11 : vec3<f32>;
        var q_ang_11 : vec3<f32>;
        lp_force_3(b_83, bond_11.x, bond_11.y, &(q_lin_11), &(q_ang_11));
        worst_0 = max(worst_0, failure_indices_0(lp_material_0(b_83.law_0.ids_3.x), b_83.law_0, stress_measures_0(b_83.law_0, q_lin_11, q_ang_11), b_83.law_0.geom1_0.w));
        e_7 = e_7 + u32(1);
    }
    lp_0[lp_view_0(k_61)] = worst_0;
    return;
}

fn sw_shape_0( i_25 : u32) -> u32
{
    return u32(4) + u32(4) * i_25;
}

fn sw_mover_0( m_6 : u32) -> u32
{
    return sw_shape_0(u32(128)) + u32(14) * m_6;
}

fn sw_piece_0( j_11 : u32) -> u32
{
    return sw_mover_0(u32(128)) + u32(16) * j_11;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_lp_view_force(@builtin(global_invocation_id) id_49 : vec3<u32>)
{
    var sign_0 : f32;
    var k_62 : u32 = id_49.x;
    if(k_62 >= (params_0.chunk_count_0))
    {
        return;
    }
    var _S710 : u32 = st_f_0(k_62, u32(0));
    var load_0 : vec4<f32> = lp_0[_S710];
    var _S711 : vec3<f32> = lp_0[_S710].xyz;
    var _S712 : vec3<f32> = lp_0[_S710 + u32(1)].xyz;
    var _S713 : u32 = u32(4) * k_62;
    var range_4 : vec4<f32> = ext_0[params_0.ext_chunks_0 + _S713];
    var _S714 : u32 = (bitcast<u32>((range_4.x)));
    var _S715 : u32 = (bitcast<u32>((range_4.y)));
    var most_0 : f32 = 0.0f;
    var e_8 : u32 = u32(0);
    var left_0 : vec3<f32> = _S711;
    var left_ang_0 : vec3<f32> = _S712;
    loop
    {
        if(e_8 < _S715)
        {
        }
        else
        {
            break;
        }
        var i_26 : u32 = (bitcast<u32>((lp_side_0(u32(5) * (_S714 + e_8)).w)));
        var bond_12 : vec4<u32> = bonds_0[i_26];
        var _S716 : u32 = bond_12.x;
        var own_0 : bool = _S716 == k_62;
        if(work_0[w_alive_0() + i_26] == u32(0))
        {
            if(own_0)
            {
                sw_0[sw_piece_0(u32(0)) + i_26] = vec4<f32>(0.0f);
            }
            e_8 = e_8 + u32(1);
            continue;
        }
        var b_84 : LpBond_0 = lp_bond_0(i_26);
        var q_lin_12 : vec3<f32>;
        var q_ang_12 : vec3<f32>;
        lp_force_3(b_84, _S716, bond_12.y, &(q_lin_12), &(q_ang_12));
        var _S717 : f32 = max(most_0, length(q_lin_12));
        if(own_0)
        {
            var idx_2 : vec4<f32> = failure_indices_0(lp_material_0(b_84.law_0.ids_3.x), b_84.law_0, stress_measures_0(b_84.law_0, q_lin_12, q_ang_12), b_84.law_0.geom1_0.w);
            sw_0[sw_piece_0(u32(0)) + i_26] = vec4<f32>(q_lin_12, max(max(idx_2.x, idx_2.y), max(idx_2.z, idx_2.w)));
        }
        var t2_2 : vec3<f32> = cross(b_84.n_6, b_84.t1_2);
        if(own_0)
        {
            sign_0 = 1.0f;
        }
        else
        {
            sign_0 = -1.0f;
        }
        var f_14 : vec3<f32> = vec3<f32>(sign_0) * (b_84.t1_2 * vec3<f32>(q_lin_12.x) + t2_2 * vec3<f32>(q_lin_12.y) + b_84.n_6 * vec3<f32>(q_lin_12.z));
        var left_1 : vec3<f32> = left_0 + f_14;
        var left_ang_1 : vec3<f32> = left_ang_0 + (vec3<f32>(sign_0) * (b_84.t1_2 * vec3<f32>(q_ang_12.x) + t2_2 * vec3<f32>(q_ang_12.y) + b_84.n_6 * vec3<f32>(q_ang_12.z)) + cross(b_84.centroid_0 - chunks_0[_S713].xyz, f_14));
        most_0 = _S717;
        left_0 = left_1;
        left_ang_0 = left_ang_1;
        e_8 = e_8 + u32(1);
    }
    var held_1 : bool = (load_0.w) != 0.0f;
    if(held_1)
    {
        sign_0 = 0.0f;
    }
    else
    {
        sign_0 = length(left_0);
    }
    var _S718 : f32 = length(_S711);
    var _S719 : f32;
    if(held_1)
    {
        _S719 = 0.0f;
    }
    else
    {
        _S719 = length(left_ang_0);
    }
    sw_0[sw_piece_0(u32(0)) + params_0.bond_count_0 + k_62] = vec4<f32>(sign_0, _S718, _S719, most_0);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_first_reset(@builtin(global_invocation_id) id_50 : vec3<u32>)
{
    var _S720 : u32 = id_50.x;
    if(_S720 == u32(0))
    {
        atomicStore(&(atom_0[a_il_cursor_0()]), u32(0));
    }
    if(_S720 < (params_0.shot_count_0))
    {
        atomicStore(&(atom_0[a_first_0(_S720)]), u32(2139095040));
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_first(@builtin(global_invocation_id) id_51 : vec3<u32>)
{
    var b_85 : u32 = id_51.x;
    var _S721 : bool;
    if(b_85 >= (params_0.body_count_0))
    {
        _S721 = true;
    }
    else
    {
        _S721 = (params_0.shot_count_0) == u32(0);
    }
    if(_S721)
    {
        return;
    }
    var shot_11 : u32;
    var _S722 : bool = struck_2(b_85, &(shot_11));
    if(!_S722)
    {
        return;
    }
    var _S723 : u32 = atomicLoad(&(atom_0[a_strike_0() + u32(9) * b_85 + u32(6)]));
    var _S724 : u32 = atomicMin(&(atom_0[a_first_0(shot_11)]), _S723);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_begin(@builtin(global_invocation_id) id_52 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_begin_1(id_52.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_tube_count(@builtin(global_invocation_id) id_53 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_tube_count_1(id_53.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_tube_base(@builtin(global_invocation_id) id_54 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_tube_base_1(id_54.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_tube_collect(@builtin(global_invocation_id) id_55 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_tube_collect_1(id_55.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_run(@builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_id) thread_4 : vec3<u32>)
{
    var b_86 : u32 = group_1.y * u32(65535) + group_1.x;
    var _S725 : bool;
    if((params_0.shot_count_0) > u32(0))
    {
        _S725 = b_86 < (params_0.body_count_0);
    }
    else
    {
        _S725 = false;
    }
    if(_S725)
    {
        il_run_1(b_86, thread_4.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_strike(@builtin(global_invocation_id) id_56 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_strike_1(id_56.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_mark(@builtin(global_invocation_id) id_57 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_mark_1(id_57.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_carry(@builtin(global_invocation_id) id_58 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_carry_1(id_58.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_il_breaks(@builtin(global_invocation_id) id_59 : vec3<u32>)
{
    if((params_0.shot_count_0) > u32(0))
    {
        il_breaks_1(id_59.x);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_begin(@builtin(global_invocation_id) id_60 : vec3<u32>)
{
    il_begin_0(id_60.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_tube_count(@builtin(global_invocation_id) id_61 : vec3<u32>)
{
    il_tube_count_0(id_61.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_tube_base(@builtin(global_invocation_id) id_62 : vec3<u32>)
{
    il_tube_base_0(id_62.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_tube_collect(@builtin(global_invocation_id) id_63 : vec3<u32>)
{
    il_tube_collect_0(id_63.x);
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
fn fr_csl_strike(@builtin(global_invocation_id) id_64 : vec3<u32>)
{
    il_strike_0(id_64.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_mark(@builtin(global_invocation_id) id_65 : vec3<u32>)
{
    il_mark_0(id_65.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_carry(@builtin(global_invocation_id) id_66 : vec3<u32>)
{
    il_carry_0(id_66.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_csl_breaks(@builtin(global_invocation_id) id_67 : vec3<u32>)
{
    il_breaks_0(id_67.x);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_cs_begin(@builtin(global_invocation_id) id_68 : vec3<u32>)
{
    var _S726 : u32 = a_counters_0();
    atomicStore(&(atom_0[_S726 + u32(18)]), u32(0));
    atomicStore(&(atom_0[_S726 + u32(19)]), u32(0));
    atomicStore(&(atom_0[a_il_cursor_0()]), u32(0));
    var _S727 : u32 = groups_of_0(cs_rows_0(), u32(64));
    set_args_0(u32(7), _S727);
    return;
}

fn cs_side_1( r_26 : u32,  side_6 : u32,  k_63 : ptr<function, u32>,  s_25 : ptr<function, u32>,  ob_5 : ptr<function, u32>,  co_5 : ptr<function, u32>,  p_23 : ptr<function, vec3<f32>>,  u_10 : ptr<function, vec3<f32>>,  v_16 : ptr<function, f32>,  m_eff_7 : ptr<function, f32>,  t_in_10 : ptr<function, f32>) -> bool
{
    (*t_in_10) = 0.0f;
    (*k_63) = u32(4294967295);
    (*s_25) = u32(4294967295);
    (*ob_5) = u32(4294967295);
    (*co_5) = u32(4294967295);
    var _S728 : vec3<f32> = vec3<f32>(0.0f);
    (*p_23) = _S728;
    (*u_10) = _S728;
    (*v_16) = 0.0f;
    (*m_eff_7) = 0.0f;
    var row_2 : u32 = cs_row_0(r_26);
    var ids_4 : vec4<u32> = (bitcast<vec4<u32>>((engine_contacts_0[row_2])));
    if((ids_4.w) == u32(0))
    {
        return false;
    }
    var _S729 : bool = side_6 == u32(0);
    var cm_1 : u32;
    if(_S729)
    {
        cm_1 = ids_4.x;
    }
    else
    {
        cm_1 = ids_4.y;
    }
    var _S730 : u32;
    if(_S729)
    {
        _S730 = ids_4.y;
    }
    else
    {
        _S730 = ids_4.x;
    }
    (*co_5) = _S730;
    var _S731 : u32 = collider_info_0[u32(2) * cm_1].x;
    (*k_63) = _S731;
    var _S732 : bool;
    if(_S731 == u32(4294967295))
    {
        _S732 = true;
    }
    else
    {
        _S732 = (*k_63) >= (params_0.chunk_count_0);
    }
    if(_S732)
    {
        _S732 = true;
    }
    else
    {
        _S732 = (collider_info_0[u32(2) * (*co_5)].z) != u32(2);
    }
    if(_S732)
    {
        return false;
    }
    (*s_25) = body_of_0((*k_63));
    var _S733 : u32 = (bitcast<u32>((colliders_0[u32(4) * (*co_5)].x)));
    (*ob_5) = _S733;
    if(_S733 == (*s_25))
    {
        _S732 = true;
    }
    else
    {
        _S732 = (*ob_5) >= (params_0.max_bodies_0);
    }
    if(_S732)
    {
        return false;
    }
    var launch_2 : u32 = collider_info_0[u32(2) * (*co_5) + u32(1)].w;
    if(launch_2 != u32(0))
    {
        _S732 = work_0[w_marks_0() + (*k_63)] == launch_2;
    }
    else
    {
        _S732 = false;
    }
    if(_S732)
    {
        return false;
    }
    var bs_1 : u32 = u32(7) * (*s_25);
    var bo_1 : u32 = u32(7) * (*ob_5);
    var inv_o_1 : f32 = bodies_0[bo_1].w;
    if(!(inv_o_1 > 0.0f))
    {
        return false;
    }
    var n_8 : vec3<f32> = engine_contacts_0[row_2 + u32(1)].xyz;
    var _S734 : vec3<f32>;
    if(_S729)
    {
        _S734 = (vec3<f32>(0) - n_8);
    }
    else
    {
        _S734 = n_8;
    }
    (*u_10) = _S734;
    var _S735 : Quat_0 = quat_of_0(bodies_0[bs_1 + u32(1)]);
    if(_S729)
    {
        _S734 = engine_contacts_0[row_2 + u32(2)].xyz;
    }
    else
    {
        _S734 = engine_contacts_0[row_2 + u32(3)].xyz;
    }
    var rs_1 : vec3<f32> = rotate_0(_S735, _S734);
    var _S736 : Quat_0 = quat_of_0(bodies_0[bo_1 + u32(1)]);
    if(_S729)
    {
        _S734 = engine_contacts_0[row_2 + u32(3)].xyz;
    }
    else
    {
        _S734 = engine_contacts_0[row_2 + u32(2)].xyz;
    }
    var ro_1 : vec3<f32> = rotate_0(_S736, _S734);
    var _S737 : vec3<f32> = bodies_0[bs_1].xyz + rs_1;
    (*p_23) = _S737;
    var gap_1 : f32 = dot(_S737 - (bodies_0[bo_1].xyz + ro_1), (*u_10));
    (*v_16) = dot(bodies_0[bo_1 + u32(3)].xyz + cross(bodies_0[bo_1 + u32(4)].xyz, ro_1) - (bodies_0[bs_1 + u32(3)].xyz + cross(bodies_0[bs_1 + u32(4)].xyz, rs_1)), (*u_10));
    var window_1 : bool = (params_0.sw_pieces_0) != u32(0);
    if(window_1)
    {
        _S732 = (collider_info_0[u32(2) * (*co_5)].x) >= (params_0.chunk_count_0);
    }
    else
    {
        _S732 = false;
    }
    var slowest_1 : f32;
    if(_S732)
    {
        slowest_1 = min(params_0.strike_speed_0, 9.81000041961669922f * params_0.dt_0);
    }
    else
    {
        slowest_1 = params_0.strike_speed_0;
    }
    if(!((*v_16) > slowest_1))
    {
        return false;
    }
    if(window_1)
    {
        _S732 = gap_1 > ((*v_16) * params_0.dt_0);
    }
    else
    {
        _S732 = false;
    }
    if(_S732)
    {
        return false;
    }
    var w_8 : f32 = bodies_0[bs_1].w + cs_angular_0((*s_25), rs_1, (*u_10)) + inv_o_1 + cs_angular_0((*ob_5), ro_1, (*u_10));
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
fn fr_cs_contacts(@builtin(global_invocation_id) id_69 : vec3<u32>)
{
    var r_27 : u32 = id_69.x;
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
        var k_64 : u32;
        var s_26 : u32;
        var ob_6 : u32;
        var co_6 : u32;
        var p_24 : vec3<f32>;
        var u_11 : vec3<f32>;
        var v_17 : f32;
        var m_eff_8 : f32;
        var t_in_11 : f32;
        var _S738 : bool = cs_side_1(r_27, side_7, &(k_64), &(s_26), &(ob_6), &(co_6), &(p_24), &(u_11), &(v_17), &(m_eff_8), &(t_in_11));
        if(_S738)
        {
            var _S739 : u32 = atomicMax(&(atom_0[a_cs_0(s_26)]), (bitcast<u32>((m_eff_8 * v_17))));
            var _S740 : u32 = atomicExchange(&(atom_0[a_cs_0(s_26) + u32(8)]), u32(1));
            if(_S740 == u32(0))
            {
                var _S741 : u32 = w_cs_bodies_0();
                var _S742 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(18)]), u32(1));
                work_0[_S741 + _S742] = s_26;
            }
        }
        side_7 = side_7 + u32(1);
    }
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_cs_gate(@builtin(global_invocation_id) id_70 : vec3<u32>)
{
    var struck_3 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(18)]));
    var any_0 : bool = struck_3 > u32(0);
    var _S743 : u32;
    if(any_0)
    {
        var _S744 : u32 = groups_of_0(cs_rows_0(), u32(64));
        _S743 = _S744;
    }
    else
    {
        _S743 = u32(0);
    }
    set_args_0(u32(8), _S743);
    var _S745 : u32 = groups_of_0(struck_3, u32(64));
    set_args_0(u32(9), _S745);
    set_args_0(u32(6), struck_3);
    if(any_0)
    {
        var _S746 : u32 = groups_of_0(params_0.chunk_count_0, u32(64));
        _S743 = _S746;
    }
    else
    {
        _S743 = u32(0);
    }
    set_args_0(u32(10), _S743);
    if(any_0)
    {
        var _S747 : u32 = groups_of_0(params_0.bond_count_0, u32(64));
        _S743 = _S747;
    }
    else
    {
        _S743 = u32(0);
    }
    set_args_0(u32(11), _S743);
    if(any_0)
    {
        var _S748 : u32 = groups_of_0(params_0.body_count_0, u32(64));
        _S743 = _S748;
    }
    else
    {
        _S743 = u32(0);
    }
    set_args_0(u32(12), _S743);
    if((params_0.sw_steps_0) != u32(0))
    {
        if(any_0)
        {
            var _S749 : u32 = groups_of_0(u32(21652), u32(64));
            _S743 = _S749;
        }
        else
        {
            _S743 = u32(0);
        }
        set_args_0(u32(34), _S743);
        if(any_0)
        {
            var _S750 : u32 = groups_of_0(u32(128), u32(64));
            _S743 = _S750;
        }
        else
        {
            _S743 = u32(0);
        }
        set_args_0(u32(35), _S743);
        set_args_0(u32(36), u32(0));
        set_args_0(u32(39), u32(0));
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_pick_a(@builtin(global_invocation_id) id_71 : vec3<u32>)
{
    cs_pick_3(id_71.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_pick_b(@builtin(global_invocation_id) id_72 : vec3<u32>)
{
    cs_pick_2(id_72.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_pick_c(@builtin(global_invocation_id) id_73 : vec3<u32>)
{
    cs_pick_1(id_73.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_pick_d(@builtin(global_invocation_id) id_74 : vec3<u32>)
{
    cs_pick_0(id_74.x);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_record(@builtin(global_invocation_id) id_75 : vec3<u32>)
{
    var _S751 : u32 = id_75.x;
    var _S752 : u32 = a_counters_0();
    var _S753 : u32 = atomicLoad(&(atom_0[_S752 + u32(18)]));
    if(_S751 >= _S753)
    {
        return;
    }
    var s_27 : u32 = work_0[w_cs_bodies_0() + _S751];
    var _S754 : u32 = a_cs_0(work_0[w_cs_bodies_0() + _S751]);
    var _S755 : u32 = atomicLoad(&(atom_0[_S754 + u32(11)]));
    var key_2 : u32 = _S755 - u32(1);
    var k_65 : u32;
    var s2_1 : u32;
    var ob_7 : u32;
    var co_7 : u32;
    var p_25 : vec3<f32>;
    var u_12 : vec3<f32>;
    var v_18 : f32;
    var m_eff_9 : f32;
    var t_in_12 : f32;
    var _S756 : bool = cs_side_1(key_2 / u32(2), key_2 % u32(2), &(k_65), &(s2_1), &(ob_7), &(co_7), &(p_25), &(u_12), &(v_18), &(m_eff_9), &(t_in_12));
    if(!_S756)
    {
        return;
    }
    var other_1 : vec4<u32> = collider_info_0[u32(2) * co_7 + u32(1)];
    var e_o_0 : f32 = (bitcast<f32>((collider_info_0[u32(2) * co_7 + u32(1)].y)));
    var _S757 : f32 = max((bitcast<f32>((collider_info_0[u32(2) * co_7 + u32(1)].z))), 0.00100000004749745f);
    var j_12 : f32 = m_eff_9 * v_18;
    var tau_3 : f32 = hertz_duration_0(m_eff_9, _S757, 1.0f / (1.0f / max(e_o_0, 1.0f) + 1.0f / geometry_0[u32(3) * k_65 + u32(1)].w), v_18);
    var _S758 : u32 = lp_body_0(s_27);
    lp_0[_S758 + u32(2)] = vec4<f32>(from_rubble_0(p_25), 3.14159274101257324f * j_12 / (2.0f * tau_3));
    lp_0[_S758 + u32(3)] = vec4<f32>(from_rubble_0(u_12), v_18);
    lp_0[_S758 + u32(4)] = vec4<f32>(m_eff_9, _S757, e_o_0, (bitcast<f32>((ob_7))));
    lp_0[_S758 + u32(5)] = vec4<f32>((bitcast<f32>((k_65))), j_12 / tau_3, 1.0f / bodies_0[u32(7) * ob_7].w, t_in_12);
    lp_0[_S758 + u32(6)] = vec4<f32>((bitcast<f32>((co_7))), (bitcast<f32>((other_1.w))), tau_3, 0.0f);
    atomicStore(&(atom_0[_S754 + u32(1)]), k_65 + u32(1));
    var _S759 : u32 = atomicAdd(&(atom_0[_S752 + u32(16)]), u32(1));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_hertz(@builtin(global_invocation_id) id_76 : vec3<u32>)
{
    var i_27 : u32 = id_76.x;
    var _S760 : bool;
    if(i_27 >= (params_0.bond_count_0))
    {
        _S760 = true;
    }
    else
    {
        _S760 = work_0[w_alive_0() + i_27] == u32(0);
    }
    if(_S760)
    {
        return;
    }
    var bond_13 : vec4<u32> = bonds_0[i_27];
    var b_87 : u32 = body_of_0(bond_13.x);
    var _S761 : bool = cs_struck_0(b_87);
    if(!_S761)
    {
        return;
    }
    var _S762 : u32 = lp_body_0(b_87);
    if(strike_share_breaks_0(bond_13, lp_0[_S762 + u32(2)].xyz, lp_0[_S762 + u32(5)].y))
    {
        work_0[w_alive_0() + i_27] = u32(0);
        var _S763 : u32 = atomicOr(&(atom_0[a_dirty_0() + b_87]), u32(1));
        var _S764 : u32 = a_counters_0();
        var _S765 : u32 = atomicAdd(&(atom_0[_S764]), u32(1));
        var _S766 : u32 = atomicAdd(&(atom_0[_S764 + u32(1)]), u32(1));
        event_broken_0(i_27);
        var _S767 : u32 = atomicAdd(&(atom_0[_S764 + u32(17)]), u32(1));
    }
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_cs_gate2(@builtin(global_invocation_id) id_77 : vec3<u32>)
{
    var _S768 : u32 = atomicLoad(&(atom_0[a_counters_0()]));
    var _S769 : u32;
    if(_S768 > u32(0))
    {
        var _S770 : u32 = groups_of_0(cs_rows_0(), u32(64));
        _S769 = _S770;
    }
    else
    {
        _S769 = u32(0);
    }
    set_args_0(u32(13), _S769);
    return;
}

fn lp_anchor_0( r_28 : u32,  side_8 : u32) -> u32
{
    return u32(22) * params_0.chunk_count_0 + u32(7) * params_0.body_count_0 + params_0.chunk_count_0 + u32(2) * r_28 + side_8;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_save(@builtin(global_invocation_id) id_78 : vec3<u32>)
{
    var r_29 : u32 = id_78.x;
    if(r_29 >= (cs_rows_0()))
    {
        return;
    }
    var row_3 : u32 = cs_row_0(r_29);
    var _S771 : vec4<u32> = (bitcast<vec4<u32>>((engine_contacts_0[row_3])));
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
        var _S772 : vec4<f32> = vec4<f32>(0.0f);
        var _S773 : bool = side_9 == u32(0);
        var col_1 : u32;
        if(_S773)
        {
            col_1 = _S771.x;
        }
        else
        {
            col_1 = _S771.y;
        }
        var k_66 : u32;
        if((_S771.w) != u32(0))
        {
            k_66 = collider_info_0[u32(2) * col_1].x;
        }
        else
        {
            k_66 = u32(4294967295);
        }
        var _S774 : bool;
        if(k_66 != u32(4294967295))
        {
            _S774 = k_66 < (params_0.chunk_count_0);
        }
        else
        {
            _S774 = false;
        }
        var _S775 : bool;
        if(_S774)
        {
            var _S776 : bool = dirty_0(body_of_0(k_66));
            _S775 = _S776;
        }
        else
        {
            _S775 = false;
        }
        var saved_0 : vec4<f32>;
        if(_S775)
        {
            var at_27 : u32 = u32(7) * body_of_0(k_66);
            var anchor_0 : vec3<f32>;
            if(_S773)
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
            saved_0 = _S772;
        }
        lp_0[lp_anchor_0(r_29, side_9)] = saved_0;
        side_9 = side_9 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_clean(@builtin(global_invocation_id) id_79 : vec3<u32>)
{
    var _S777 : u32 = id_79.x;
    var _S778 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(18)]));
    if(_S777 >= _S778)
    {
        return;
    }
    var _S779 : u32 = a_cs_0(work_0[w_cs_bodies_0() + _S777]);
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
        atomicStore(&(atom_0[_S779 + w_9]), u32(0));
        w_9 = w_9 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_fix(@builtin(global_invocation_id) id_80 : vec3<u32>)
{
    var r_30 : u32 = id_80.x;
    if(r_30 >= (cs_rows_0()))
    {
        return;
    }
    var row_4 : u32 = cs_row_0(r_30);
    var _S780 : vec4<u32> = (bitcast<vec4<u32>>((engine_contacts_0[row_4])));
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
            col_2 = _S780.x;
        }
        else
        {
            col_2 = _S780.y;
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
        var _S781 : u32 = row_4 + u32(6);
        engine_contacts_0[_S781] = vec4<f32>(1.0f, 1.0f, 0.0f, engine_contacts_0[_S781].w);
        engine_contacts_0[row_4 + u32(7)][i32(1)] = 0.0f;
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_count(@builtin(global_invocation_id) id_81 : vec3<u32>)
{
    var k_67 : u32 = id_81.x;
    if(k_67 >= (params_0.chunk_count_0))
    {
        return;
    }
    var s_28 : u32 = body_of_0(k_67);
    var _S782 : bool = cs_struck_0(s_28);
    if(!_S782)
    {
        return;
    }
    var _S783 : u32 = a_cs_0(s_28);
    var _S784 : u32 = atomicMax(&(atom_0[_S783 + u32(3)]), ~k_67);
    if(((info_0[k_67] & (u32(1)))) != u32(0))
    {
        atomicStore(&(atom_0[_S783 + u32(4)]), u32(1));
    }
    var _S785 : u32 = atomicAdd(&(atom_0[_S783 + u32(5)]), u32(1));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_base(@builtin(global_invocation_id) id_82 : vec3<u32>)
{
    var _S786 : u32 = id_82.x;
    var _S787 : u32 = a_counters_0();
    var _S788 : u32 = atomicLoad(&(atom_0[_S787 + u32(18)]));
    if(_S786 >= _S788)
    {
        return;
    }
    var _S789 : u32 = a_cs_0(work_0[w_cs_bodies_0() + _S786]);
    var _S790 : u32 = atomicLoad(&(atom_0[_S789 + u32(5)]));
    var _S791 : u32 = atomicAdd(&(atom_0[_S787 + u32(19)]), _S790);
    atomicStore(&(atom_0[_S789 + u32(6)]), _S791);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_cs_collect(@builtin(global_invocation_id) id_83 : vec3<u32>)
{
    var k_68 : u32 = id_83.x;
    if(k_68 >= (params_0.chunk_count_0))
    {
        return;
    }
    var s_29 : u32 = body_of_0(k_68);
    var _S792 : bool = cs_struck_0(s_29);
    if(!_S792)
    {
        return;
    }
    var _S793 : u32 = w_cs_list_0();
    var _S794 : u32 = a_cs_0(s_29);
    var _S795 : u32 = atomicLoad(&(atom_0[_S794 + u32(6)]));
    var _S796 : u32 = _S793 + _S795;
    var _S797 : u32 = atomicAdd(&(atom_0[_S794 + u32(7)]), u32(1));
    work_0[_S796 + _S797] = k_68;
    return;
}

fn cs_load_0( k_69 : u32,  s_30 : u32)
{
    var _S798 : u32 = a_cs_0(s_30);
    var _S799 : u32 = atomicLoad(&(atom_0[_S798 + u32(4)]));
    var supported_0 : bool = _S799 != u32(0);
    var fixed_2 : bool;
    if(((info_0[k_69] & (u32(1)))) != u32(0))
    {
        fixed_2 = true;
    }
    else
    {
        if(!supported_0)
        {
            var _S800 : u32 = atomicLoad(&(atom_0[_S798 + u32(3)]));
            fixed_2 = (~_S800) == k_69;
        }
        else
        {
            fixed_2 = false;
        }
    }
    var _S801 : u32 = lp_body_0(s_30);
    var _S802 : u32 = u32(7) * s_30;
    var q_40 : Quat_0;
    var origin_17 : vec3<f32>;
    structure_pose_4(s_30, _S802, &(q_40), &(origin_17));
    var qi_1 : Quat_0 = conj_0(q_40);
    var force_4 : vec3<f32> = rotate_0(qi_1, lp_0[_S801 + u32(3)].xyz * vec3<f32>(lp_0[_S801 + u32(2)].w));
    var contact_22 : vec3<f32> = rotate_0(qi_1, lp_0[_S801 + u32(2)].xyz - origin_17);
    var _S803 : u32 = u32(4) * k_69;
    var c0_5 : vec4<f32> = chunks_0[_S803];
    var _S804 : vec3<f32> = vec3<f32>(0.0f);
    var _S805 : u32 = atomicLoad(&(atom_0[_S798 + u32(1)]));
    var f_15 : vec3<f32>;
    var t_16 : vec3<f32>;
    if(_S805 == (k_69 + u32(1)))
    {
        var _S806 : vec3<f32> = cross(contact_22 - c0_5.xyz, force_4);
        f_15 = force_4;
        t_16 = _S806;
    }
    else
    {
        f_15 = _S804;
        t_16 = _S804;
    }
    var inv_mass_7 : f32 = bodies_0[_S802].w;
    var _S807 : bool;
    if(!supported_0)
    {
        _S807 = inv_mass_7 > 0.0f;
    }
    else
    {
        _S807 = false;
    }
    if(_S807)
    {
        var _S808 : u32 = u32(2) * s_30;
        var com_8 : vec3<f32> = frames_0[_S808].xyz;
        var p_26 : Quat_0 = quat_of_0(frames_0[_S808 + u32(1)]);
        var alpha_1 : vec3<f32> = rotate_0(p_26, bodies_0[_S802 + u32(2)].xyz * rotate_0(conj_0(p_26), cross(contact_22 - com_8, force_4)));
        var c1_4 : vec4<f32> = chunks_0[_S803 + u32(1)];
        var c2_5 : vec4<f32> = chunks_0[_S803 + u32(2)];
        var _S809 : f32 = alpha_1.x;
        var _S810 : f32 = c1_4.w;
        var _S811 : f32 = alpha_1.y;
        var _S812 : f32 = c2_5.x;
        var _S813 : f32 = alpha_1.z;
        var _S814 : f32 = c2_5.y;
        var t_17 : vec3<f32> = t_16 - vec3<f32>(c1_4.x * _S809 + _S810 * _S811 + _S812 * _S813, _S810 * _S809 + c1_4.y * _S811 + _S814 * _S813, _S812 * _S809 + _S814 * _S811 + c1_4.z * _S813);
        f_15 = f_15 - vec3<f32>(c0_5.w) * (force_4 * vec3<f32>(inv_mass_7) + cross(alpha_1, c0_5.xyz - com_8));
        t_16 = t_17;
    }
    var _S815 : u32 = st_f_0(k_69, u32(14));
    var _S816 : f32;
    if(fixed_2)
    {
        _S816 = 1.0f;
    }
    else
    {
        _S816 = 0.0f;
    }
    lp_0[_S815] = vec4<f32>(f_15, _S816);
    lp_0[_S815 + u32(1)] = vec4<f32>(t_16, 0.0f);
    var c_31 : u32 = u32(0);
    loop
    {
        if(c_31 < u32(2))
        {
        }
        else
        {
            break;
        }
        var _S817 : u32 = st_x_0(k_69, u32(14), c_31);
        var _S818 : vec4<f32> = vec4<f32>(0.0f);
        lp_0[_S817] = _S818;
        lp_0[_S817 + u32(1)] = _S818;
        c_31 = c_31 + u32(1);
    }
    var _S819 : u32 = st_d_0(k_69, u32(14));
    var _S820 : vec4<f32> = vec4<f32>(0.0f);
    lp_0[_S819] = _S820;
    lp_0[_S819 + u32(1)] = _S820;
    return;
}

fn device_group_barrier_0()
{
    storageBarrier(); textureBarrier(); workgroupBarrier();;
    return;
}

fn cs_break_0( i_28 : u32,  s_31 : u32)
{
    var bond_14 : vec4<u32> = bonds_0[i_28];
    var b_88 : LpBond_0 = lp_bond_0(i_28);
    var _S821 : u32 = bond_14.x;
    var _S822 : u32 = bond_14.y;
    var q_lin_13 : vec3<f32>;
    var q_ang_13 : vec3<f32>;
    st_force_2(b_88, _S821, _S822, u32(14), u32(0), &(q_lin_13), &(q_ang_13));
    if((params_0.load_model_0) == u32(1))
    {
        var b_lin_0 : vec3<f32>;
        var b_ang_0 : vec3<f32>;
        lp_force_2(b_88, _S821, _S822, &(b_lin_0), &(b_ang_0));
        q_lin_13 = q_lin_13 + b_lin_0;
        q_ang_13 = q_ang_13 + b_ang_0;
    }
    var idx_3 : vec4<f32> = failure_indices_0(lp_material_0(b_88.law_0.ids_3.x), b_88.law_0, stress_measures_0(b_88.law_0, q_lin_13, q_ang_13), b_88.law_0.geom1_0.w);
    if((max(max(idx_3.x, idx_3.y), max(idx_3.z, idx_3.w))) >= 1.0f)
    {
        work_0[w_alive_0() + i_28] = u32(0);
        var _S823 : u32 = atomicOr(&(atom_0[a_dirty_0() + s_31]), u32(1));
        var _S824 : u32 = a_counters_0();
        var _S825 : u32 = atomicAdd(&(atom_0[_S824]), u32(1));
        var _S826 : u32 = atomicAdd(&(atom_0[_S824 + u32(1)]), u32(1));
        event_broken_0(i_28);
        var _S827 : u32 = atomicAdd(&(atom_0[_S824 + u32(17)]), u32(1));
    }
    return;
}

@compute
@workgroup_size(256, 1, 1)
fn fr_cs_solve(@builtin(workgroup_id) group_3 : vec3<u32>, @builtin(local_invocation_id) thread_6 : vec3<u32>)
{
    var _S828 : bool;
    var j3_0 : u32;
    var s_32 : u32 = work_0[w_cs_bodies_0() + group_3.x];
    var t_18 : u32 = thread_6.x;
    var _S829 : u32 = a_cs_0(work_0[w_cs_bodies_0() + group_3.x]);
    var _S830 : u32 = atomicLoad(&(atom_0[_S829 + u32(6)]));
    var _S831 : u32 = atomicLoad(&(atom_0[_S829 + u32(5)]));
    var j_13 : u32 = t_18;
    loop
    {
        if(j_13 < _S831)
        {
        }
        else
        {
            break;
        }
        cs_load_0(work_0[w_cs_list_0() + _S830 + j_13], s_32);
        j_13 = j_13 + u32(256);
    }
    device_group_barrier_0();
    var j2_1 : u32 = t_18;
    loop
    {
        if(j2_1 < _S831)
        {
        }
        else
        {
            break;
        }
        var k_70 : u32 = work_0[w_cs_list_0() + _S830 + j2_1];
        var _S832 : u32 = st_f_0(work_0[w_cs_list_0() + _S830 + j2_1], u32(14));
        if((lp_0[_S832].w) == 0.0f)
        {
            var _S833 : bool = lp_factor_0(k_70);
            _S828 = !_S833;
        }
        else
        {
            _S828 = false;
        }
        if(_S828)
        {
            lp_0[_S832][i32(3)] = 1.0f;
            var _S834 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(64));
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
            if(j3_0 < _S831)
            {
            }
            else
            {
                break;
            }
            st_sweep_0(work_0[w_cs_list_0() + _S830 + j3_0], u32(14), sweep_0 % u32(2), params_0.cs_c1_0, params_0.cs_c2_0);
            j3_0 = j3_0 + u32(256);
        }
        device_group_barrier_0();
        sweep_0 = sweep_0 + u32(1);
    }
    j3_0 = t_18;
    loop
    {
        if(j3_0 < _S831)
        {
        }
        else
        {
            break;
        }
        var k_71 : u32 = work_0[w_cs_list_0() + _S830 + j3_0];
        var range_5 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * work_0[w_cs_list_0() + _S830 + j3_0]];
        var _S835 : u32 = (bitcast<u32>((range_5.x)));
        var _S836 : u32 = (bitcast<u32>((range_5.y)));
        var e_9 : u32 = u32(0);
        loop
        {
            if(e_9 < _S836)
            {
            }
            else
            {
                break;
            }
            var i_29 : u32 = adj_bond_0(_S835 + e_9);
            if((bonds_0[i_29].x) == k_71)
            {
                _S828 = work_0[w_alive_0() + i_29] != u32(0);
            }
            else
            {
                _S828 = false;
            }
            if(_S828)
            {
                cs_break_0(i_29, s_32);
            }
            e_9 = e_9 + u32(1);
        }
        j3_0 = j3_0 + u32(256);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_gp_pieces(@builtin(global_invocation_id) id_84 : vec3<u32>)
{
    var k_72 : u32 = id_84.x;
    if(k_72 >= (params_0.chunk_count_0))
    {
        return;
    }
    var mark_0 : u32 = work_0[w_carry_0() + k_72];
    var _S837 : bool;
    if(work_0[w_carry_0() + k_72] != u32(0))
    {
        _S837 = ((mark_0 & (u32(2147483648)))) != u32(0);
    }
    else
    {
        _S837 = false;
    }
    if(_S837)
    {
        atomicStore(&(atom_0[a_il_0(body_of_0(k_72))]), u32(1));
    }
    return;
}

fn gp_plug_chunk_0( k_73 : u32,  mark_1 : u32) -> bool
{
    var b_89 : u32 = body_of_0(k_73);
    var _S838 : bool;
    if(((mark_1 & (u32(2147483648)))) == u32(0))
    {
        var _S839 : u32 = atomicLoad(&(atom_0[a_il_0(b_89)]));
        _S838 = _S839 == u32(0);
    }
    else
    {
        _S838 = false;
    }
    if(_S838)
    {
        _S838 = (bodies_0[u32(7) * b_89].w) > 0.0f;
    }
    else
    {
        _S838 = false;
    }
    return _S838;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_gp_mass(@builtin(global_invocation_id) id_85 : vec3<u32>)
{
    var k_74 : u32 = id_85.x;
    if(k_74 >= (params_0.chunk_count_0))
    {
        return;
    }
    var mark_2 : u32 = work_0[w_carry_0() + k_74];
    if(work_0[w_carry_0() + k_74] == u32(0))
    {
        return;
    }
    var s_33 : u32 = ((mark_2 & (u32(1073741823)))) - u32(1);
    var in_plug_0 : bool = gp_plug_chunk_0(k_74, mark_2);
    if(in_plug_0)
    {
        add64_0(a_il_0(s_33) + u32(2), chunks_0[u32(4) * k_74].w, params_0.scale_m_0);
    }
    var _S840 : u32 = atomicLoad(&(atom_0[a_cs_0(s_33) + u32(1)]));
    var _S841 : bool;
    if(k_74 == (_S840 - u32(1)))
    {
        _S841 = in_plug_0;
    }
    else
    {
        _S841 = false;
    }
    if(_S841)
    {
        var _S842 : u32 = atomicOr(&(atom_0[a_il_0(s_33) + u32(1)]), u32(1));
    }
    if(((mark_2 & (u32(1073741824)))) != u32(0))
    {
        _S841 = !in_plug_0;
    }
    else
    {
        _S841 = false;
    }
    if(_S841)
    {
        var _S843 : u32 = atomicOr(&(atom_0[a_il_0(s_33) + u32(1)]), u32(2));
    }
    return;
}

fn gp_exchange_0( s_34 : u32,  d_28 : ptr<function, vec3<f32>>,  v_wall_2 : ptr<function, vec3<f32>>,  v_r_2 : ptr<function, f32>,  closing_2 : ptr<function, f32>) -> bool
{
    var _S844 : u32 = lp_body_0(s_34);
    (*d_28) = to_rubble_0(lp_0[_S844 + u32(3)].xyz);
    var _S845 : vec3<f32> = lp_0[_S844].xyz;
    (*v_wall_2) = _S845;
    var m_s_0 : f32 = lp_0[_S844 + u32(5)].z;
    var _S846 : u32 = a_il_0(s_34);
    var plug_mass_2 : f32 = read64_0(_S846 + u32(2), params_0.scale_m_0);
    var _S847 : f32 = max(dot(bodies_0[u32(7) * (bitcast<u32>((lp_0[_S844 + u32(4)].w))) + u32(3)].xyz - _S845, (*d_28)), 0.0f);
    (*closing_2) = _S847;
    (*v_r_2) = m_s_0 * _S847 / (m_s_0 + plug_mass_2);
    var _S848 : u32 = atomicLoad(&(atom_0[_S846 + u32(1)]));
    var _S849 : bool;
    if(_S848 == u32(1))
    {
        _S849 = plug_mass_2 > 0.0f;
    }
    else
    {
        _S849 = false;
    }
    return _S849;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_gp_carry(@builtin(global_invocation_id) id_86 : vec3<u32>)
{
    var k_75 : u32 = id_86.x;
    if(k_75 >= (params_0.chunk_count_0))
    {
        return;
    }
    var mark_3 : u32 = work_0[w_carry_0() + k_75];
    var _S850 : bool;
    if(work_0[w_carry_0() + k_75] == u32(0))
    {
        _S850 = true;
    }
    else
    {
        var _S851 : bool = gp_plug_chunk_0(k_75, mark_3);
        _S850 = !_S851;
    }
    if(_S850)
    {
        return;
    }
    var d_29 : vec3<f32>;
    var v_wall_3 : vec3<f32>;
    var v_r_3 : f32;
    var closing_3 : f32;
    var _S852 : bool = gp_exchange_0(((mark_3 & (u32(1073741823)))) - u32(1), &(d_29), &(v_wall_3), &(v_r_3), &(closing_3));
    if(!_S852)
    {
        return;
    }
    var _S853 : u32 = body_of_0(k_75);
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
        var _S854 : vec3<f32> = v_wall_3 + d_29 * vec3<f32>(v_r_3);
        bodies_0[u32(7) * (_S853 + region_6 * params_0.max_bodies_0) + u32(3)].x = _S854.x;
        bodies_0[u32(7) * (_S853 + region_6 * params_0.max_bodies_0) + u32(3)].y = _S854.y;
        bodies_0[u32(7) * (_S853 + region_6 * params_0.max_bodies_0) + u32(3)].z = _S854.z;
        region_6 = region_6 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_gp_striker(@builtin(global_invocation_id) id_87 : vec3<u32>)
{
    var _S855 : u32 = id_87.x;
    var _S856 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(18)]));
    if(_S855 >= _S856)
    {
        return;
    }
    var s_35 : u32 = work_0[w_cs_bodies_0() + _S855];
    var d_30 : vec3<f32>;
    var v_wall_4 : vec3<f32>;
    var v_r_4 : f32;
    var closing_4 : f32;
    var _S857 : bool = gp_exchange_0(work_0[w_cs_bodies_0() + _S855], &(d_30), &(v_wall_4), &(v_r_4), &(closing_4));
    if(!_S857)
    {
        return;
    }
    var _S858 : u32 = lp_body_0(s_35);
    var sb_3 : u32 = (bitcast<u32>((lp_0[_S858 + u32(4)].w)));
    var _S859 : u32 = u32(7) * sb_3;
    var _S860 : vec3<f32> = bodies_0[_S859 + u32(3)].xyz + d_30 * vec3<f32>((v_r_4 - closing_4));
    var _S861 : vec3<f32> = bodies_0[_S859].xyz + d_30 * vec3<f32>(((closing_4 - v_r_4) * clamp(lp_0[_S858 + u32(5)].w, 0.0f, params_0.dt_0)));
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
        bodies_0[at_29].x = _S861.x;
        bodies_0[at_29].y = _S861.y;
        bodies_0[at_29].z = _S861.z;
        bodies_0[at_29 + u32(3)].x = _S860.x;
        bodies_0[at_29 + u32(3)].y = _S860.y;
        bodies_0[at_29 + u32(3)].z = _S860.z;
        region_7 = region_7 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_gp_clean(@builtin(global_invocation_id) id_88 : vec3<u32>)
{
    var k_76 : u32 = id_88.x;
    if(k_76 >= (params_0.chunk_count_0))
    {
        return;
    }
    var _S862 : u32 = w_carry_0() + k_76;
    var mark_4 : u32 = work_0[_S862];
    if(work_0[_S862] == u32(0))
    {
        return;
    }
    work_0[_S862] = u32(0);
    atomicStore(&(atom_0[a_il_0(body_of_0(k_76))]), u32(0));
    var s_36 : u32 = ((mark_4 & (u32(1073741823)))) - u32(1);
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
        atomicStore(&(atom_0[a_il_0(s_36) + w_10]), u32(0));
        w_10 = w_10 + u32(1);
    }
    lp_0[lp_body_0(s_36)] = vec4<f32>(0.0f);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_gi_begin(@builtin(global_invocation_id) id_89 : vec3<u32>)
{
    var _S863 : u32 = a_counters_0();
    atomicStore(&(atom_0[_S863 + u32(18)]), u32(0));
    atomicStore(&(atom_0[_S863 + u32(19)]), u32(0));
    return;
}

var<workgroup> g_gi_x_0 : array<f32, i32(256)>;

var<workgroup> g_gi_m_0 : array<f32, i32(256)>;

fn gi_acc_0( lo_6 : ptr<function, u32>,  hi_6 : ptr<function, u32>,  value_5 : f32)
{
    var x_10 : f32 = round(value_5 * 1.073741824e+09f);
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
        var _S864 : u32 = ~g_0;
        if(l_6 == u32(0))
        {
            l_5 = u32(1);
        }
        else
        {
            l_5 = u32(0);
        }
        var _S865 : u32 = _S864 + l_5;
        l_5 = l_6;
        g_1 = _S865;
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
    var _S866 : u32;
    var _S867 : u32;
    if(negative_0)
    {
        var _S868 : u32 = ~lo_7 + u32(1);
        var _S869 : u32 = ~hi_7;
        if(_S868 == u32(0))
        {
            _S866 = u32(1);
        }
        else
        {
            _S866 = u32(0);
        }
        _S866 = _S869 + _S866;
        _S867 = _S868;
    }
    else
    {
        _S866 = hi_7;
        _S867 = lo_7;
    }
    var v_19 : f32 = (f32(_S866) * 4.294967296e+09f + f32(_S867)) / 1.073741824e+09f;
    var _S870 : f32;
    if(negative_0)
    {
        _S870 = - v_19;
    }
    else
    {
        _S870 = v_19;
    }
    return _S870;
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
    var _S871 : f32 = r_31 * r_31;
    var _S872 : f32 = r_31 + 1.0f;
    var _S873 : u32 = u32(floor(0.5f * _S872));
    var best_2 : f32 = abs(2.0f * r_31 * cos(1.57079637050628662f * r_31) / (1.0f - _S871));
    var l_7 : u32 = u32(1);
    loop
    {
        if(l_7 <= _S873)
        {
        }
        else
        {
            break;
        }
        var a_15 : f32 = 6.28318548202514648f * f32(l_7) / _S872;
        var _S874 : f32 = max(best_2, abs((sin(a_15) - sin(r_31 * a_15) / r_31) / (1.0f - 1.0f / _S871)));
        var _S875 : u32 = l_7 + u32(1);
        best_2 = _S874;
        l_7 = _S875;
    }
    return best_2;
}

fn gi_factor_0( s_37 : u32,  t_19 : u32,  base_3 : u32,  count_3 : u32) -> f32
{
    var _S876 : bool;
    var x2_0 : f32 = 0.0f;
    var mm_0 : f32 = 0.0f;
    var j_14 : u32 = t_19;
    loop
    {
        if(j_14 < count_3)
        {
        }
        else
        {
            break;
        }
        var u_14 : vec3<f32> = lp_0[st_x_0(work_0[w_cs_list_0() + base_3 + j_14], u32(14), u32(0))].xyz;
        var _S877 : f32 = max(x2_0, dot(u_14, u_14));
        var _S878 : f32 = max(mm_0, chunks_0[u32(4) * work_0[w_cs_list_0() + base_3 + j_14]].w);
        var j_15 : u32 = j_14 + u32(256);
        x2_0 = _S877;
        mm_0 = _S878;
        j_14 = j_15;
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
            var _S879 : u32 = t_19 + step_6;
            g_gi_x_0[t_19] = max(g_gi_x_0[t_19], g_gi_x_0[_S879]);
            g_gi_m_0[t_19] = max(g_gi_m_0[t_19], g_gi_m_0[_S879]);
        }
        workgroupBarrier();
        step_6 = (step_6 >> (u32(1)));
    }
    var x2_1 : f32 = g_gi_x_0[i32(0)];
    var mm_1 : f32 = g_gi_m_0[i32(0)];
    var xn_0 : f32 = sqrt(g_gi_x_0[i32(0)]);
    var _S880 : u32 = lp_body_0(s_37);
    var f0_0 : f32 = lp_0[_S880 + u32(2)].w;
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
    var i_30 : u32 = u32(0);
    loop
    {
        if(i_30 < u32(5))
        {
        }
        else
        {
            break;
        }
        lo_8[i_30] = u32(0);
        hi_8[i_30] = u32(0);
        i_30 = i_30 + u32(1);
    }
    var j2_2 : u32 = t_19;
    loop
    {
        if(any_1)
        {
            _S876 = j2_2 < count_3;
        }
        else
        {
            _S876 = false;
        }
        if(_S876)
        {
        }
        else
        {
            break;
        }
        var _S881 : u32 = st_x_0(work_0[w_cs_list_0() + base_3 + j2_2], u32(14), u32(0));
        var u_15 : vec3<f32> = lp_0[_S881].xyz;
        var th_0 : vec3<f32> = lp_0[_S881 + u32(1)].xyz;
        var _S882 : u32 = st_f_0(work_0[w_cs_list_0() + base_3 + j2_2], u32(14));
        var _S883 : u32 = u32(4) * work_0[w_cs_list_0() + base_3 + j2_2];
        var c0_6 : vec4<f32> = chunks_0[_S883];
        var c1_5 : vec4<f32> = chunks_0[_S883 + u32(1)];
        var c2_6 : vec4<f32> = chunks_0[_S883 + u32(2)];
        var _S884 : f32 = th_0.x;
        var _S885 : f32 = c1_5.w;
        var _S886 : f32 = th_0.y;
        var _S887 : f32 = c2_6.x;
        var _S888 : f32 = th_0.z;
        var _S889 : f32 = c2_6.y;
        var ith_0 : vec3<f32> = vec3<f32>(c1_5.x * _S884 + _S885 * _S886 + _S887 * _S888, _S885 * _S884 + c1_5.y * _S886 + _S889 * _S888, _S887 * _S884 + _S889 * _S886 + c1_5.z * _S888);
        var _S890 : f32 = (dot(lp_0[_S882].xyz, u_15) + dot(lp_0[_S882 + u32(1)].xyz, th_0)) / (f0_0 * xn_0);
        var _S891 : u32 = lo_8[i32(0)];
        var _S892 : u32 = hi_8[i32(0)];
        gi_acc_0(&(_S891), &(_S892), _S890);
        lo_8[i32(0)] = _S891;
        hi_8[i32(0)] = _S892;
        var _S893 : f32 = c0_6.w;
        var _S894 : f32 = (_S893 * dot(u_15, u_15) + dot(th_0, ith_0)) / (mm_1 * x2_1);
        var _S895 : u32 = lo_8[i32(1)];
        var _S896 : u32 = hi_8[i32(1)];
        gi_acc_0(&(_S895), &(_S896), _S894);
        lo_8[i32(1)] = _S895;
        hi_8[i32(1)] = _S896;
        var p_27 : vec3<f32> = u_15 * vec3<f32>((_S893 / (mm_1 * xn_0)));
        var _S897 : f32 = p_27.x;
        var _S898 : u32 = lo_8[i32(2)];
        var _S899 : u32 = hi_8[i32(2)];
        gi_acc_0(&(_S898), &(_S899), _S897);
        lo_8[i32(2)] = _S898;
        hi_8[i32(2)] = _S899;
        var _S900 : f32 = p_27.y;
        var _S901 : u32 = lo_8[i32(3)];
        var _S902 : u32 = hi_8[i32(3)];
        gi_acc_0(&(_S901), &(_S902), _S900);
        lo_8[i32(3)] = _S901;
        hi_8[i32(3)] = _S902;
        var _S903 : f32 = p_27.z;
        var _S904 : u32 = lo_8[i32(4)];
        var _S905 : u32 = hi_8[i32(4)];
        gi_acc_0(&(_S904), &(_S905), _S903);
        lo_8[i32(4)] = _S904;
        hi_8[i32(4)] = _S905;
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
        var _S906 : u32 = u32(5) * t_19 + i2_2;
        g_gi_lo_0[_S906] = lo_8[i2_2];
        g_gi_hi_0[_S906] = hi_8[i2_2];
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
                var _S907 : u32 = g_gi_hi_0[o_11];
                if(sum_5 < (g_gi_lo_0[a_16]))
                {
                    j_14 = u32(1);
                }
                else
                {
                    j_14 = u32(0);
                }
                g_gi_hi_0[a_16] = g_gi_hi_0[a_16] + (_S907 + j_14);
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
    var inv_mass_8 : f32 = bodies_0[u32(7) * s_37].w;
    var _S908 : u32 = atomicLoad(&(atom_0[a_cs_0(s_37) + u32(4)]));
    if(_S908 == u32(0))
    {
        _S876 = inv_mass_8 > 0.0f;
    }
    else
    {
        _S876 = false;
    }
    var inertia_1 : f32;
    if(_S876)
    {
        inertia_1 = inertia_0 - mm_1 * inv_mass_8 * dot(p_sum_0, p_sum_0);
    }
    else
    {
        inertia_1 = inertia_0;
    }
    var w_11 : f32 = f0_0 * xn_0 * work_sum_0;
    var m_7 : f32 = mm_1 * x2_1 * inertia_1;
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
        any_1 = m_7 > 0.0f;
    }
    else
    {
        any_1 = false;
    }
    var omega_0 : f32;
    if(any_1)
    {
        omega_0 = sqrt(w_11 / m_7);
    }
    else
    {
        omega_0 = 0.0f;
    }
    var _S909 : u32 = _S880 + u32(6);
    var tau_4 : f32 = lp_0[_S909].z;
    if(t_19 == u32(0))
    {
        any_1 = count_3 > u32(0);
    }
    else
    {
        any_1 = false;
    }
    if(any_1)
    {
        lp_0[_S909][i32(3)] = omega_0;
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

fn gi_depth_0( k_77 : u32,  contact_23 : vec3<f32>,  u_16 : vec3<f32>) -> f32
{
    var _S910 : f32 = max(dot(chunks_0[u32(4) * k_77].xyz - contact_23, u_16), 0.0f);
    var at_30 : u32 = k_77;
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
        var _S911 : u32 = u32(4) * at_30;
        var _S912 : vec3<f32> = chunks_0[_S911].xyz;
        var range_6 : vec4<f32> = ext_0[params_0.ext_chunks_0 + _S911];
        var _S913 : u32 = (bitcast<u32>((range_6.x)));
        var _S914 : u32 = (bitcast<u32>((range_6.y)));
        var best_3 : f32 = 0.0f;
        var next_2 : u32 = u32(4294967295);
        var e_10 : u32 = u32(0);
        loop
        {
            if(e_10 < _S914)
            {
            }
            else
            {
                break;
            }
            var i_31 : u32 = adj_bond_0(_S913 + e_10);
            if(work_0[w_alive_0() + i_31] == u32(0))
            {
                e_10 = e_10 + u32(1);
                continue;
            }
            var bond_15 : vec4<u32> = bonds_0[i_31];
            var _S915 : u32 = bond_15.x;
            var o_12 : u32;
            if(_S915 == at_30)
            {
                o_12 = bond_15.y;
            }
            else
            {
                o_12 = _S915;
            }
            var d_31 : vec3<f32> = chunks_0[u32(4) * o_12].xyz - _S912;
            var along_2 : f32 = dot(d_31, u_16);
            var _S916 : bool;
            if(along_2 > 0.0f)
            {
                _S916 = (along_2 * along_2) >= (0.25f * dot(d_31, d_31));
            }
            else
            {
                _S916 = false;
            }
            var _S917 : bool;
            if(_S916)
            {
                _S917 = along_2 > best_3;
            }
            else
            {
                _S917 = false;
            }
            var next_3 : u32;
            var best_4 : f32;
            if(_S917)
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
            e_10 = e_10 + u32(1);
        }
        if(next_2 == u32(4294967295))
        {
            return dot(chunks_0[_S911].xyz - contact_23, u_16) + _S910;
        }
        var _S918 : u32 = hop_0 + u32(1);
        at_30 = next_2;
        hop_0 = _S918;
    }
    var _S919 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(512));
    return 0.0f;
}

fn gp_in_cylinder_0( p_28 : vec3<f32>,  contact_24 : vec3<f32>,  axis_4 : vec3<f32>,  depth_3 : f32,  radius_1 : f32) -> bool
{
    var d_32 : vec3<f32> = p_28 - contact_24;
    var along_3 : f32 = dot(d_32, axis_4);
    var _S920 : bool;
    if(along_3 >= -9.99999997475242708e-07f)
    {
        _S920 = along_3 <= (depth_3 + 9.99999997475242708e-07f);
    }
    else
    {
        _S920 = false;
    }
    if(_S920)
    {
        _S920 = (length(d_32 - axis_4 * vec3<f32>(along_3))) <= (radius_1 + 9.99999997475242708e-07f);
    }
    else
    {
        _S920 = false;
    }
    return _S920;
}

fn gi_energy_breaks_0( mat_2 : JointMaterial_0,  law_1 : JointBond_0,  idx_4 : vec4<f32>,  q_lin_14 : vec3<f32>,  q_ang_14 : vec3<f32>) -> bool
{
    var kn_0 : f32 = law_1.stiff0_0.x;
    var ks_0 : f32 = law_1.stiff0_0.y;
    var psi_c_0 : f32;
    if(ks_0 > 0.0f)
    {
        var _S921 : f32 = q_lin_14.x;
        var _S922 : f32 = q_lin_14.y;
        psi_c_0 = (_S921 * _S921 + _S922 * _S922) / ks_0;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    var _S923 : f32 = law_1.stiff0_0.z;
    var l_ts_0 : f32;
    if(_S923 > 0.0f)
    {
        var _S924 : f32 = q_ang_14.x;
        l_ts_0 = _S924 * _S924 / _S923;
    }
    else
    {
        l_ts_0 = 0.0f;
    }
    var _S925 : f32 = psi_c_0 + l_ts_0;
    var _S926 : f32 = law_1.stiff0_0.w;
    if(_S926 > 0.0f)
    {
        var _S927 : f32 = q_ang_14.y;
        psi_c_0 = _S927 * _S927 / _S926;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    var _S928 : f32 = _S925 + psi_c_0;
    var _S929 : f32 = law_1.stiff1_0.x;
    if(_S929 > 0.0f)
    {
        var _S930 : f32 = q_ang_14.z;
        psi_c_0 = _S930 * _S930 / _S929;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    var _S931 : f32 = _S928 + psi_c_0;
    var _S932 : f32 = q_lin_14.z;
    var _S933 : bool;
    if(_S932 > 0.0f)
    {
        _S933 = kn_0 > 0.0f;
    }
    else
    {
        _S933 = false;
    }
    if(_S933)
    {
        psi_c_0 = _S932 * _S932 / kn_0;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    var psi_ts_0 : f32 = 0.5f * (_S931 + psi_c_0);
    if(_S932 < 0.0f)
    {
        _S933 = kn_0 > 0.0f;
    }
    else
    {
        _S933 = false;
    }
    if(_S933)
    {
        psi_c_0 = 0.5f * _S932 * _S932 / kn_0;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    var _S934 : f32 = idx_4.x;
    var _S935 : f32 = idx_4.y;
    var tension_1 : bool = _S934 >= _S935;
    if(tension_1)
    {
        l_ts_0 = _S934;
    }
    else
    {
        l_ts_0 = _S935;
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
    var _S936 : f32 = max(idx_4.z, idx_4.w);
    var a_17 : f32 = law_1.geom0_0.x;
    if(l_ts_0 > 1.0f)
    {
        _S933 = psi_ts_0 >= (g_ts_0 * a_17 * l_ts_0);
    }
    else
    {
        _S933 = false;
    }
    if(_S933)
    {
        _S933 = true;
    }
    else
    {
        if(_S936 > 1.0f)
        {
            _S933 = psi_c_0 > 0.0f;
        }
        else
        {
            _S933 = false;
        }
        if(_S933)
        {
            _S933 = psi_c_0 >= (mat_2.energy_0.w * a_17 * _S936);
        }
        else
        {
            _S933 = false;
        }
    }
    return _S933;
}

fn gp_fracture_energy_0( mat_3 : JointMaterial_0,  law_2 : JointBond_0,  idx_5 : vec4<f32>,  q_lin_15 : vec3<f32>,  q_ang_15 : vec3<f32>,  energy_rule_0 : bool) -> f32
{
    var _S937 : f32 = idx_5.x;
    var _S938 : f32 = idx_5.y;
    var tension_2 : bool = _S937 >= _S938;
    var l_ts_1 : f32;
    if(tension_2)
    {
        l_ts_1 = _S937;
    }
    else
    {
        l_ts_1 = _S938;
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
    var _S939 : f32 = max(idx_5.z, idx_5.w);
    var a_18 : f32 = law_2.geom0_0.x;
    var _S940 : bool = _S939 > l_ts_1;
    var crushing_0 : bool;
    if(energy_rule_0)
    {
        var kn_1 : f32 = law_2.stiff0_0.x;
        var ks_1 : f32 = law_2.stiff0_0.y;
        var psi_c_1 : f32;
        if(ks_1 > 0.0f)
        {
            var _S941 : f32 = q_lin_15.x;
            var _S942 : f32 = q_lin_15.y;
            psi_c_1 = (_S941 * _S941 + _S942 * _S942) / ks_1;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        var _S943 : f32 = law_2.stiff0_0.z;
        var r_ts_0 : f32;
        if(_S943 > 0.0f)
        {
            var _S944 : f32 = q_ang_15.x;
            r_ts_0 = _S944 * _S944 / _S943;
        }
        else
        {
            r_ts_0 = 0.0f;
        }
        var _S945 : f32 = psi_c_1 + r_ts_0;
        var _S946 : f32 = law_2.stiff0_0.w;
        if(_S946 > 0.0f)
        {
            var _S947 : f32 = q_ang_15.y;
            psi_c_1 = _S947 * _S947 / _S946;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        var _S948 : f32 = _S945 + psi_c_1;
        var _S949 : f32 = law_2.stiff1_0.x;
        if(_S949 > 0.0f)
        {
            var _S950 : f32 = q_ang_15.z;
            psi_c_1 = _S950 * _S950 / _S949;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        var _S951 : f32 = _S948 + psi_c_1;
        var _S952 : f32 = q_lin_15.z;
        if(_S952 > 0.0f)
        {
            crushing_0 = kn_1 > 0.0f;
        }
        else
        {
            crushing_0 = false;
        }
        if(crushing_0)
        {
            psi_c_1 = _S952 * _S952 / kn_1;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        var psi_ts_1 : f32 = 0.5f * (_S951 + psi_c_1);
        if(_S952 < 0.0f)
        {
            crushing_0 = kn_1 > 0.0f;
        }
        else
        {
            crushing_0 = false;
        }
        if(crushing_0)
        {
            psi_c_1 = 0.5f * _S952 * _S952 / kn_1;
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
        if(_S939 > 1.0f)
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
            r_c_0 = psi_c_1 / (mat_3.energy_0.w * a_18 * _S939);
        }
        else
        {
            r_c_0 = 0.0f;
        }
        crushing_0 = r_c_0 > r_ts_0;
    }
    else
    {
        crushing_0 = _S940;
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

fn gp_verdict_break_0( i_32 : u32,  s_38 : u32,  scale_4 : f32,  contact_25 : vec3<f32>,  axis_5 : vec3<f32>,  depth_4 : f32,  radius_2 : f32,  local_1 : f32)
{
    var bond_16 : vec4<u32> = bonds_0[i_32];
    var b_90 : LpBond_0 = lp_bond_0(i_32);
    var r_32 : f32 = length(b_90.centroid_0 - contact_25);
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
        near_0 = gp_in_cylinder_0(b_90.centroid_0, contact_25, axis_5, depth_4, radius_2);
    }
    var f_16 : f32;
    if(near_0)
    {
        f_16 = params_0.gi_scale_0;
    }
    else
    {
        f_16 = scale_4;
    }
    var _S953 : u32 = bond_16.x;
    var _S954 : u32 = bond_16.y;
    var q_lin_16 : vec3<f32>;
    var q_ang_16 : vec3<f32>;
    st_force_0(b_90, _S953, _S954, u32(14), u32(0), &(q_lin_16), &(q_ang_16));
    q_lin_16 = q_lin_16 * vec3<f32>(f_16);
    q_ang_16 = q_ang_16 * vec3<f32>(f_16);
    if((params_0.load_model_0) == u32(1))
    {
        var b_lin_1 : vec3<f32>;
        var b_ang_1 : vec3<f32>;
        lp_force_0(b_90, _S953, _S954, &(b_lin_1), &(b_ang_1));
        q_lin_16 = q_lin_16 + b_lin_1;
        q_ang_16 = q_ang_16 + b_ang_1;
    }
    var mat_4 : JointMaterial_0 = lp_material_0(b_90.law_0.ids_3.x);
    var idx_6 : vec4<f32> = failure_indices_0(mat_4, b_90.law_0, stress_measures_0(b_90.law_0, q_lin_16, q_ang_16), b_90.law_0.geom1_0.w);
    var broken_0 : bool;
    if(near_0)
    {
        broken_0 = (max(max(idx_6.x, idx_6.y), max(idx_6.z, idx_6.w))) >= 1.0f;
    }
    else
    {
        broken_0 = gi_energy_breaks_0(mat_4, b_90.law_0, idx_6, q_lin_16, q_ang_16);
    }
    if(broken_0)
    {
        work_0[w_alive_0() + i_32] = u32(0);
        var _S955 : u32 = atomicOr(&(atom_0[a_dirty_0() + s_38]), u32(1));
        var _S956 : u32 = a_counters_0();
        var _S957 : u32 = atomicAdd(&(atom_0[_S956]), u32(1));
        var _S958 : u32 = atomicAdd(&(atom_0[_S956 + u32(1)]), u32(1));
        event_broken_0(i_32);
        var _S959 : u32 = atomicAdd(&(atom_0[_S956 + u32(17)]), u32(1));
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
            add64_0(a_il_0(s_38) + u32(4), gp_fracture_energy_0(mat_4, b_90.law_0, idx_6, q_lin_16, q_ang_16, !near_0), 1024.0f);
        }
    }
    return;
}

fn gp_verdict_0( s_39 : u32,  t_20 : u32,  base_4 : u32,  count_4 : u32)
{
    var _S960 : f32 = params_0.gi_scale_0;
    var _S961 : f32 = gi_factor_0(s_39, t_20, base_4, count_4);
    var _S962 : f32 = _S960 * _S961;
    device_group_barrier_0();
    var _S963 : u32 = u32(7) * s_39;
    var sq_0 : Quat_0;
    var s_origin_0 : vec3<f32>;
    structure_pose_0(s_39, _S963, &(sq_0), &(s_origin_0));
    var _S964 : u32 = lp_body_0(s_39);
    var r3_0 : vec4<f32> = lp_0[_S964 + u32(3)];
    var r4_0 : vec4<f32> = lp_0[_S964 + u32(4)];
    var r5_0 : vec4<f32> = lp_0[_S964 + u32(5)];
    var _S965 : vec3<f32> = lp_0[_S964 + u32(2)].xyz;
    var contact_26 : vec3<f32> = rotate_0(conj_0(sq_0), _S965 - s_origin_0);
    var _S966 : vec3<f32> = lp_0[_S964 + u32(3)].xyz;
    var axis_6 : vec3<f32> = rotate_0(conj_0(sq_0), _S966);
    var _S967 : u32 = a_cs_0(s_39);
    var _S968 : u32 = atomicLoad(&(atom_0[_S967 + u32(1)]));
    var entry_10 : u32 = _S968 - u32(1);
    var _S969 : u32 = atomicLoad(&(atom_0[_S967 + u32(11)]));
    var instep_0 : bool = _S969 != u32(0);
    var local_2 : f32;
    if(instep_0)
    {
        local_2 = 0.0f;
    }
    else
    {
        local_2 = r4_0.x;
    }
    var _S970 : bool;
    if(instep_0)
    {
        _S970 = count_4 > u32(0);
    }
    else
    {
        _S970 = false;
    }
    var depth_5 : f32;
    if(_S970)
    {
        var _S971 : f32 = gi_depth_0(entry_10, contact_26, axis_6);
        depth_5 = _S971;
    }
    else
    {
        depth_5 = local_2;
    }
    var _S972 : f32 = max(r4_0.y, 0.00100000004749745f);
    var _S973 : f32 = max(r3_0.w, 0.00100000004749745f);
    var radius_3 : f32;
    if(instep_0)
    {
        radius_3 = depth_5 + sqrt(_S972 * pow(15.0f * r4_0.x * _S973 * _S973 / (16.0f * (1.0f / (1.0f / max(r4_0.z, 1.0f) + 1.0f / geometry_0[u32(3) * entry_10 + u32(1)].w)) * sqrt(_S972)), 0.40000000596046448f));
    }
    else
    {
        radius_3 = -1.0f;
    }
    if((params_0.gi_mode_0) == u32(7))
    {
        _S970 = instep_0;
    }
    else
    {
        _S970 = false;
    }
    var j_16 : u32;
    if(_S970)
    {
        j_16 = u32(1);
    }
    else
    {
        j_16 = u32(0);
    }
    var _S974 : u32 = group_uniform_0(j_16, t_20);
    var plug_4 : bool = _S974 != u32(0);
    device_group_barrier_0();
    j_16 = t_20;
    loop
    {
        if(j_16 < count_4)
        {
        }
        else
        {
            break;
        }
        var k_78 : u32 = work_0[w_cs_list_0() + base_4 + j_16];
        var e_11 : u32;
        if(plug_4)
        {
            var _S975 : u32 = s_39 + u32(1);
            if(gp_in_cylinder_0(chunks_0[u32(4) * k_78].xyz, contact_26, axis_6, depth_5, radius_3))
            {
                e_11 = u32(0);
            }
            else
            {
                e_11 = u32(2147483648);
            }
            var mark_5 : u32 = (_S975 | (e_11));
            if(k_78 == entry_10)
            {
                _S970 = true;
            }
            else
            {
                _S970 = il_crossed_0(k_78, _S965 - _S966 * vec3<f32>(_S972), _S966, depth_5 + 2.0f * _S972, _S972);
            }
            var mark_6 : u32;
            if(_S970)
            {
                mark_6 = (mark_5 | (u32(1073741824)));
            }
            else
            {
                mark_6 = mark_5;
            }
            work_0[w_carry_0() + k_78] = mark_6;
        }
        var range_7 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * k_78];
        var _S976 : u32 = (bitcast<u32>((range_7.x)));
        var _S977 : u32 = (bitcast<u32>((range_7.y)));
        e_11 = u32(0);
        loop
        {
            if(e_11 < _S977)
            {
            }
            else
            {
                break;
            }
            var i_33 : u32 = adj_bond_0(_S976 + e_11);
            if((bonds_0[i_33].x) == k_78)
            {
                _S970 = work_0[w_alive_0() + i_33] != u32(0);
            }
            else
            {
                _S970 = false;
            }
            if(_S970)
            {
                gp_verdict_break_0(i_33, s_39, _S962, contact_26, axis_6, depth_5, radius_3, local_2);
            }
            e_11 = e_11 + u32(1);
        }
        j_16 = j_16 + u32(256);
    }
    if(!plug_4)
    {
        return;
    }
    device_group_barrier_0();
    if(t_20 == u32(0))
    {
        var _S978 : u32 = atomicLoad(&(atom_0[a_dirty_0() + s_39]));
        _S970 = _S978 != u32(0);
    }
    else
    {
        _S970 = false;
    }
    if(_S970)
    {
        var work_e_0 : f32 = read64_0(a_il_0(s_39) + u32(4), 1024.0f);
        var m_s_1 : f32 = r5_0.z;
        il_impulse_0(s_39, (bitcast<u32>((r4_0.w))), m_s_1, _S965, _S966, m_s_1 * (_S973 - sqrt(max(_S973 * _S973 - 2.0f * work_e_0 / m_s_1, 0.0f))));
        lp_0[_S964] = vec4<f32>(bodies_0[_S963 + u32(3)].xyz, 0.0f);
    }
    return;
}

fn gi_verdict_break_0( i_34 : u32,  s_40 : u32,  scale_5 : f32,  contact_27 : vec3<f32>,  depth_6 : f32,  local_3 : f32)
{
    var bond_17 : vec4<u32> = bonds_0[i_34];
    var b_91 : LpBond_0 = lp_bond_0(i_34);
    var r_33 : f32 = length(b_91.centroid_0 - contact_27);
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
    var f_17 : f32;
    if(energy_1)
    {
        f_17 = params_0.gi_scale_0;
    }
    else
    {
        f_17 = scale_5;
    }
    var _S979 : u32 = bond_17.x;
    var _S980 : u32 = bond_17.y;
    var q_lin_17 : vec3<f32>;
    var q_ang_17 : vec3<f32>;
    st_force_1(b_91, _S979, _S980, u32(14), u32(0), &(q_lin_17), &(q_ang_17));
    q_lin_17 = q_lin_17 * vec3<f32>(f_17);
    q_ang_17 = q_ang_17 * vec3<f32>(f_17);
    if((params_0.load_model_0) == u32(1))
    {
        var b_lin_2 : vec3<f32>;
        var b_ang_2 : vec3<f32>;
        lp_force_1(b_91, _S979, _S980, &(b_lin_2), &(b_ang_2));
        q_lin_17 = q_lin_17 + b_lin_2;
        q_ang_17 = q_ang_17 + b_ang_2;
    }
    var mat_5 : JointMaterial_0 = lp_material_0(b_91.law_0.ids_3.x);
    var idx_7 : vec4<f32> = failure_indices_0(mat_5, b_91.law_0, stress_measures_0(b_91.law_0, q_lin_17, q_ang_17), b_91.law_0.geom1_0.w);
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
        broken_1 = gi_energy_breaks_0(mat_5, b_91.law_0, idx_7, q_lin_17, q_ang_17);
    }
    else
    {
        broken_1 = (max(max(idx_7.x, idx_7.y), max(idx_7.z, idx_7.w))) >= 1.0f;
    }
    if(broken_1)
    {
        work_0[w_alive_0() + i_34] = u32(0);
        var _S981 : u32 = atomicOr(&(atom_0[a_dirty_0() + s_40]), u32(1));
        var _S982 : u32 = a_counters_0();
        var _S983 : u32 = atomicAdd(&(atom_0[_S982]), u32(1));
        var _S984 : u32 = atomicAdd(&(atom_0[_S982 + u32(1)]), u32(1));
        event_broken_0(i_34);
        var _S985 : u32 = atomicAdd(&(atom_0[_S982 + u32(17)]), u32(1));
    }
    return;
}

fn gi_verdict_0( s_41 : u32,  t_21 : u32,  base_5 : u32,  count_5 : u32)
{
    if((params_0.gi_mode_0) >= u32(6))
    {
        gp_verdict_0(s_41, t_21, base_5, count_5);
        return;
    }
    var scale_6 : f32 = params_0.gi_scale_0;
    var scale_7 : f32;
    if((params_0.gi_mode_0) != u32(5))
    {
        var _S986 : f32 = gi_factor_0(s_41, t_21, base_5, count_5);
        var scale_8 : f32 = scale_6 * _S986;
        device_group_barrier_0();
        scale_7 = scale_8;
    }
    else
    {
        scale_7 = scale_6;
    }
    var _S987 : u32 = a_cs_0(s_41);
    var _S988 : u32 = atomicLoad(&(atom_0[_S987 + u32(11)]));
    var predicted_0 : bool = _S988 == u32(0);
    var local_4 : f32;
    if(predicted_0)
    {
        local_4 = lp_0[lp_body_0(s_41) + u32(4)].x;
    }
    else
    {
        local_4 = 0.0f;
    }
    var sq_1 : Quat_0;
    var s_origin_1 : vec3<f32>;
    structure_pose_5(s_41, u32(7) * s_41, &(sq_1), &(s_origin_1));
    var _S989 : u32 = lp_body_0(s_41);
    var contact_28 : vec3<f32> = rotate_0(conj_0(sq_1), lp_0[_S989 + u32(2)].xyz - s_origin_1);
    var _S990 : bool;
    if(!predicted_0)
    {
        _S990 = count_5 > u32(0);
    }
    else
    {
        _S990 = false;
    }
    var depth_7 : f32;
    if(_S990)
    {
        var u_17 : vec3<f32> = rotate_0(conj_0(sq_1), lp_0[_S989 + u32(3)].xyz);
        var _S991 : u32 = atomicLoad(&(atom_0[_S987 + u32(1)]));
        var _S992 : f32 = gi_depth_0(_S991 - u32(1), contact_28, u_17);
        depth_7 = _S992;
    }
    else
    {
        depth_7 = local_4;
    }
    device_group_barrier_0();
    var j_17 : u32 = t_21;
    loop
    {
        if(j_17 < count_5)
        {
        }
        else
        {
            break;
        }
        var k_79 : u32 = work_0[w_cs_list_0() + base_5 + j_17];
        var range_8 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * work_0[w_cs_list_0() + base_5 + j_17]];
        var _S993 : u32 = (bitcast<u32>((range_8.x)));
        var _S994 : u32 = (bitcast<u32>((range_8.y)));
        var e_12 : u32 = u32(0);
        loop
        {
            if(e_12 < _S994)
            {
            }
            else
            {
                break;
            }
            var i_35 : u32 = adj_bond_0(_S993 + e_12);
            if((bonds_0[i_35].x) == k_79)
            {
                _S990 = work_0[w_alive_0() + i_35] != u32(0);
            }
            else
            {
                _S990 = false;
            }
            if(_S990)
            {
                gi_verdict_break_0(i_35, s_41, scale_7, contact_28, depth_7, local_4);
            }
            e_12 = e_12 + u32(1);
        }
        j_17 = j_17 + u32(256);
    }
    return;
}

fn gi_break_0( i_36 : u32,  s_42 : u32,  scale_9 : f32,  contact_29 : vec3<f32>,  local_5 : f32)
{
    var bond_18 : vec4<u32> = bonds_0[i_36];
    var b_92 : LpBond_0 = lp_bond_0(i_36);
    if((length(b_92.centroid_0 - contact_29)) <= local_5)
    {
        return;
    }
    var _S995 : u32 = bond_18.x;
    var _S996 : u32 = bond_18.y;
    var q_lin_18 : vec3<f32>;
    var q_ang_18 : vec3<f32>;
    st_force_2(b_92, _S995, _S996, u32(14), u32(0), &(q_lin_18), &(q_ang_18));
    var _S997 : vec3<f32> = vec3<f32>(scale_9);
    q_lin_18 = q_lin_18 * _S997;
    q_ang_18 = q_ang_18 * _S997;
    if((params_0.load_model_0) == u32(1))
    {
        var b_lin_3 : vec3<f32>;
        var b_ang_3 : vec3<f32>;
        lp_force_2(b_92, _S995, _S996, &(b_lin_3), &(b_ang_3));
        q_lin_18 = q_lin_18 + b_lin_3;
        q_ang_18 = q_ang_18 + b_ang_3;
    }
    var idx_8 : vec4<f32> = failure_indices_0(lp_material_0(b_92.law_0.ids_3.x), b_92.law_0, stress_measures_0(b_92.law_0, q_lin_18, q_ang_18), b_92.law_0.geom1_0.w);
    if((max(max(idx_8.x, idx_8.y), max(idx_8.z, idx_8.w))) >= 1.0f)
    {
        work_0[w_alive_0() + i_36] = u32(0);
        var _S998 : u32 = atomicOr(&(atom_0[a_dirty_0() + s_42]), u32(1));
        var _S999 : u32 = a_counters_0();
        var _S1000 : u32 = atomicAdd(&(atom_0[_S999]), u32(1));
        var _S1001 : u32 = atomicAdd(&(atom_0[_S999 + u32(1)]), u32(1));
        event_broken_0(i_36);
        var _S1002 : u32 = atomicAdd(&(atom_0[_S999 + u32(17)]), u32(1));
    }
    return;
}

@compute
@workgroup_size(256, 1, 1)
fn fr_gi_solve(@builtin(workgroup_id) group_4 : vec3<u32>, @builtin(local_invocation_id) thread_7 : vec3<u32>)
{
    var _S1003 : bool;
    var j3_1 : u32;
    var t_22 : u32 = thread_7.x;
    var _S1004 : u32 = group_4.x;
    var _S1005 : u32 = a_counters_0();
    var _S1006 : u32 = atomicLoad(&(atom_0[_S1005 + u32(18)]));
    var j_18 : u32;
    if(_S1004 < _S1006)
    {
        j_18 = u32(1);
    }
    else
    {
        j_18 = u32(0);
    }
    var _S1007 : u32 = group_uniform_0(j_18, t_22);
    if(_S1007 == u32(0))
    {
        return;
    }
    var s_43 : u32 = work_0[w_cs_bodies_0() + _S1004];
    var _S1008 : u32 = a_cs_0(work_0[w_cs_bodies_0() + _S1004]);
    var base_6 : u32 = atomicLoad(&(atom_0[_S1008 + u32(6)]));
    var count_6 : u32 = atomicLoad(&(atom_0[_S1008 + u32(5)]));
    j_18 = t_22;
    loop
    {
        if(j_18 < count_6)
        {
        }
        else
        {
            break;
        }
        cs_load_0(work_0[w_cs_list_0() + base_6 + j_18], s_43);
        j_18 = j_18 + u32(256);
    }
    device_group_barrier_0();
    var j2_3 : u32 = t_22;
    loop
    {
        if(j2_3 < count_6)
        {
        }
        else
        {
            break;
        }
        var k_80 : u32 = work_0[w_cs_list_0() + base_6 + j2_3];
        var _S1009 : u32 = st_f_0(work_0[w_cs_list_0() + base_6 + j2_3], u32(14));
        if((lp_0[_S1009].w) == 0.0f)
        {
            var _S1010 : bool = lp_factor_0(k_80);
            _S1003 = !_S1010;
        }
        else
        {
            _S1003 = false;
        }
        if(_S1003)
        {
            lp_0[_S1009][i32(3)] = 1.0f;
            if((lp_intact_0(k_80)) != u32(0))
            {
                var _S1011 : u32 = atomicOr(&(atom_0[_S1005 + u32(3)]), u32(64));
            }
        }
        j2_3 = j2_3 + u32(256);
    }
    device_group_barrier_0();
    var _S1012 : u32 = group_uniform_0(clamp(u32(2) * u32(ceil(32.0f * pow(f32(max(count_6, u32(1))), 0.3333333432674408f))), u32(256), params_0.gi_sweeps_0), t_22);
    var sweep_1 : u32 = u32(0);
    loop
    {
        if(sweep_1 < _S1012)
        {
        }
        else
        {
            break;
        }
        j3_1 = t_22;
        loop
        {
            if(j3_1 < count_6)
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
        gi_verdict_0(s_43, t_22, base_6, count_6);
        return;
    }
    var scale_10 : f32 = params_0.gi_scale_0;
    var scale_11 : f32;
    if((params_0.gi_mode_0) == u32(2))
    {
        var _S1013 : f32 = gi_factor_0(s_43, t_22, base_6, count_6);
        var scale_12 : f32 = scale_10 * _S1013;
        device_group_barrier_0();
        scale_11 = scale_12;
    }
    else
    {
        scale_11 = scale_10;
    }
    var _S1014 : u32 = atomicLoad(&(atom_0[_S1008 + u32(11)]));
    var _S1015 : f32;
    if(_S1014 == u32(0))
    {
        _S1015 = lp_0[lp_body_0(s_43) + u32(4)].x;
    }
    else
    {
        _S1015 = 0.0f;
    }
    var sq_2 : Quat_0;
    var s_origin_2 : vec3<f32>;
    structure_pose_6(s_43, u32(7) * s_43, &(sq_2), &(s_origin_2));
    var _S1016 : vec3<f32> = rotate_0(conj_0(sq_2), lp_0[lp_body_0(s_43) + u32(2)].xyz - s_origin_2);
    j3_1 = t_22;
    loop
    {
        if(j3_1 < count_6)
        {
        }
        else
        {
            break;
        }
        var k_81 : u32 = work_0[w_cs_list_0() + base_6 + j3_1];
        var range_9 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * work_0[w_cs_list_0() + base_6 + j3_1]];
        var _S1017 : u32 = (bitcast<u32>((range_9.x)));
        var _S1018 : u32 = (bitcast<u32>((range_9.y)));
        var e_13 : u32 = u32(0);
        loop
        {
            if(e_13 < _S1018)
            {
            }
            else
            {
                break;
            }
            var i_37 : u32 = adj_bond_0(_S1017 + e_13);
            if((bonds_0[i_37].x) == k_81)
            {
                _S1003 = work_0[w_alive_0() + i_37] != u32(0);
            }
            else
            {
                _S1003 = false;
            }
            if(_S1003)
            {
                gi_break_0(i_37, s_43, scale_11, _S1016, _S1015);
            }
            e_13 = e_13 + u32(1);
        }
        j3_1 = j3_1 + u32(256);
    }
    return;
}

fn crushable_0( k_82 : u32) -> bool
{
    return (((bitcast<u32>((crush_tab_0[u32(2) * k_82 + u32(1)].z))) & (u32(1)))) != u32(0);
}

fn crush_flags_0( k_83 : u32) -> u32
{
    return (bitcast<u32>((crush_rw_0[k_83].w)));
}

fn crush_record_0( k_84 : u32,  step_7 : vec4<f32>,  cause_0 : u32)
{
    var st_6 : vec4<f32> = crush_rw_0[k_84];
    var flags_1 : u32 = (bitcast<u32>((crush_rw_0[k_84].w)));
    var flags_2 : u32;
    if((step_7.w) != 0.0f)
    {
        var _S1019 : u32 = (((((flags_1 | (u32(1)))) | (u32(2)))) | (((cause_0 << (u32(4))))));
        var _S1020 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(24)]), u32(1));
        flags_2 = _S1019;
    }
    else
    {
        flags_2 = flags_1;
    }
    crush_rw_0[k_84] = vec4<f32>(step_7.x, max(st_6.y, step_7.y), max(st_6.z, step_7.z), (bitcast<f32>((flags_2))));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_blast(@builtin(global_invocation_id) id_90 : vec3<u32>)
{
    var k_85 : u32 = id_90.x;
    var _S1021 : bool;
    if(k_85 >= (params_0.chunk_count_0))
    {
        _S1021 = true;
    }
    else
    {
        _S1021 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1021)
    {
        return;
    }
    var w_12 : vec4<f32> = crush_rw_0[crush_0.r_blast_0 + k_85];
    var _S1022 : f32 = crush_rw_0[crush_0.r_blast_0 + k_85].x;
    if(!(_S1022 > 0.0f))
    {
        _S1021 = !((w_12.y) > 0.0f);
    }
    else
    {
        _S1021 = false;
    }
    if(_S1021)
    {
        _S1021 = !((w_12.z) > 0.0f);
    }
    else
    {
        _S1021 = false;
    }
    if(_S1021)
    {
        return;
    }
    crush_rw_0[crush_0.r_blast_0 + k_85] = vec4<f32>(0.0f);
    if(!crushable_0(k_85))
    {
        _S1021 = true;
    }
    else
    {
        _S1021 = (((crush_flags_0(k_85)) & (u32(1)))) != u32(0);
    }
    if(_S1021)
    {
        return;
    }
    var d_33 : f32 = crush_rw_0[k_85].x + _S1022;
    var step_8 : vec4<f32>;
    if(d_33 >= 1.0f)
    {
        step_8 = vec4<f32>(1.0f, w_12.y, w_12.z, 1.0f);
    }
    else
    {
        step_8 = vec4<f32>(d_33, w_12.y, w_12.z, 0.0f);
    }
    crush_record_0(k_85, step_8, u32(3));
    return;
}

struct Sym_0
{
     d_34 : vec3<f32>,
     o_13 : vec3<f32>,
};

fn sym_zero_0() -> Sym_0
{
    var s_44 : Sym_0;
    var _S1023 : vec3<f32> = vec3<f32>(0.0f);
    s_44.d_34 = _S1023;
    s_44.o_13 = _S1023;
    return s_44;
}

fn sym_outer_0( r_34 : vec3<f32>,  f_18 : vec3<f32>) -> Sym_0
{
    var s_45 : Sym_0;
    s_45.d_34 = r_34 * f_18;
    var _S1024 : f32 = r_34.x;
    var _S1025 : f32 = f_18.y;
    var _S1026 : f32 = r_34.y;
    var _S1027 : f32 = f_18.x;
    var _S1028 : f32 = f_18.z;
    var _S1029 : f32 = r_34.z;
    s_45.o_13 = vec3<f32>(0.5f) * vec3<f32>(_S1024 * _S1025 + _S1026 * _S1027, _S1024 * _S1028 + _S1029 * _S1027, _S1026 * _S1028 + _S1029 * _S1025);
    return s_45;
}

fn sym_add_0( a_19 : Sym_0,  b_93 : Sym_0) -> Sym_0
{
    var s_46 : Sym_0;
    s_46.d_34 = a_19.d_34 + b_93.d_34;
    s_46.o_13 = a_19.o_13 + b_93.o_13;
    return s_46;
}

fn add_load_0( w_13 : ptr<function, Sym_0>,  f_sum_0 : ptr<function, vec3<f32>>,  spread_0 : ptr<function, vec4<f32>>,  r_35 : vec3<f32>,  f_19 : vec3<f32>)
{
    (*w_13) = sym_add_0((*w_13), sym_outer_0(r_35, f_19));
    (*f_sum_0) = (*f_sum_0) + f_19;
    var m_8 : f32 = length(f_19);
    (*spread_0) = (*spread_0) + vec4<f32>(vec3<f32>(m_8) * r_35, m_8);
    return;
}

fn add_load_1( w_14 : ptr<function, Sym_0>,  f_sum_1 : ptr<function, vec3<f32>>,  spread_1 : ptr<function, vec4<f32>>,  r_36 : vec3<f32>,  f_20 : vec3<f32>)
{
    (*w_14) = sym_add_0((*w_14), sym_outer_0(r_36, f_20));
    (*f_sum_1) = (*f_sum_1) + f_20;
    var m_9 : f32 = length(f_20);
    (*spread_1) = (*spread_1) + vec4<f32>(vec3<f32>(m_9) * r_36, m_9);
    return;
}

fn flow_virial_0( k_86 : u32,  q_41 : Quat_0,  origin_18 : vec3<f32>,  centre_1 : vec3<f32>,  wf_0 : ptr<function, Sym_0>,  total_0 : ptr<function, f32>)
{
    (*wf_0) = sym_zero_0();
    (*total_0) = 0.0f;
    var adj_0 : vec4<f32> = crush_tab_0[crush_0.t_adj_0 + k_86];
    var first_2 : u32 = (bitcast<u32>((adj_0.x)));
    var _S1030 : u32 = (bitcast<u32>((adj_0.y)));
    var j_19 : u32 = first_2;
    loop
    {
        if(j_19 < (first_2 + _S1030))
        {
        }
        else
        {
            break;
        }
        var bi_0 : u32 = (bitcast<u32>((crush_tab_0[crush_0.t_list_0 + j_19 / u32(4)][j_19 % u32(4)])));
        if(work_0[w_alive_0() + bi_0] == u32(0))
        {
            j_19 = j_19 + u32(1);
            continue;
        }
        var l_8 : f32 = crush_rw_0[crush_0.r_flow_0 + bi_0 / u32(4)][bi_0 % u32(4)];
        if(!((crush_rw_0[crush_0.r_flow_0 + bi_0 / u32(4)][bi_0 % u32(4)]) > 0.0f))
        {
            j_19 = j_19 + u32(1);
            continue;
        }
        var r_37 : vec3<f32> = origin_18 + rotate_0(q_41, crush_tab_0[crush_0.t_bonds_0 + bi_0].xyz) - centre_1;
        var n_9 : vec3<f32> = rotate_0(q_41, crush_tab_0[crush_0.t_normal_0 + bi_0].xyz);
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
        j_19 = j_19 + u32(1);
    }
    return;
}

fn bond_centroid_0( k_87 : u32,  q_42 : Quat_0,  origin_19 : vec3<f32>,  centre_2 : vec3<f32>) -> vec4<f32>
{
    var adj_1 : vec4<f32> = crush_tab_0[crush_0.t_adj_0 + k_87];
    var first_3 : u32 = (bitcast<u32>((adj_1.x)));
    var _S1031 : u32 = (bitcast<u32>((adj_1.y)));
    var _S1032 : vec3<f32> = vec3<f32>(0.0f);
    var j_20 : u32 = first_3;
    var sum_6 : vec3<f32> = _S1032;
    var area_1 : f32 = 0.0f;
    loop
    {
        if(j_20 < (first_3 + _S1031))
        {
        }
        else
        {
            break;
        }
        var bi_1 : u32 = (bitcast<u32>((crush_tab_0[crush_0.t_list_0 + j_20 / u32(4)][j_20 % u32(4)])));
        if(work_0[w_alive_0() + bi_1] == u32(0))
        {
            j_20 = j_20 + u32(1);
            continue;
        }
        var bc_0 : vec4<f32> = crush_tab_0[crush_0.t_bonds_0 + bi_1];
        var _S1033 : f32 = bc_0.w;
        var area_2 : f32 = area_1 + _S1033;
        sum_6 = sum_6 + vec3<f32>(_S1033) * (origin_19 + rotate_0(q_42, bc_0.xyz) - centre_2);
        area_1 = area_2;
        j_20 = j_20 + u32(1);
    }
    if(area_1 > 0.0f)
    {
        sum_6 = sum_6 / vec3<f32>(area_1);
    }
    else
    {
        sum_6 = _S1032;
    }
    return vec4<f32>(sum_6, area_1);
}

fn balanced_0( w_15 : Sym_0,  f_21 : vec3<f32>,  spread_2 : vec4<f32>,  bonds_1 : vec4<f32>) -> Sym_0
{
    var at_31 : vec3<f32>;
    if((bonds_1.w) > 0.0f)
    {
        at_31 = bonds_1.xyz;
    }
    else
    {
        var _S1034 : f32 = spread_2.w;
        if(_S1034 > 0.0f)
        {
            at_31 = spread_2.xyz / vec3<f32>(_S1034);
        }
        else
        {
            at_31 = vec3<f32>(0.0f);
        }
    }
    return sym_add_0(w_15, sym_outer_0(at_31, (vec3<f32>(0) - f_21)));
}

fn sym_norm2_0( s_47 : Sym_0) -> f32
{
    var _S1035 : vec3<f32> = s_47.d_34;
    var _S1036 : vec3<f32> = s_47.o_13;
    return dot(_S1035, _S1035) + 2.0f * dot(_S1036, _S1036);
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
    var _S1037 : f32 = pq_0.x;
    if(!(_S1037 > 0.0f))
    {
        return 0.0f;
    }
    var _S1038 : f32 = max(pq_0.y - (m0_0.y + m0_0.z * _S1037), _S1037 - m0_0.x);
    var _S1039 : f32;
    if(_S1038 > 0.0f)
    {
        _S1039 = _S1038;
    }
    else
    {
        _S1039 = 0.0f;
    }
    return _S1039;
}

fn crush_two_0( a_20 : Sym_0,  dt_a_0 : f32,  b_94 : Sym_0,  dt_b_0 : f32,  k_88 : u32,  damage_2 : f32) -> vec4<f32>
{
    var _S1040 : u32 = u32(2) * k_88;
    var m0_1 : vec4<f32> = crush_tab_0[_S1040];
    var m1_1 : vec4<f32> = crush_tab_0[_S1040 + u32(1)];
    var _S1041 : f32 = m1_1.y;
    var pa_4 : vec2<f32> = crush_invariants_0(a_20, _S1041);
    var pb_5 : vec2<f32> = crush_invariants_0(b_94, _S1041);
    var ea_0 : f32 = crush_excess_0(pa_4, m0_1);
    var _S1042 : bool = dt_b_0 > 0.0f;
    var eb_0 : f32;
    if(_S1042)
    {
        eb_0 = crush_excess_0(pb_5, m0_1);
    }
    else
    {
        eb_0 = 0.0f;
    }
    var d_35 : f32 = damage_2 + (ea_0 * ea_0 * dt_a_0 + eb_0 * eb_0 * dt_b_0) / (m1_1.x * m0_1.w);
    var peak_2 : vec2<f32>;
    if(_S1042)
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

fn crush_loads_flow_0( k_89 : u32)
{
    var slot_25 : u32 = body_of_0(k_89);
    var b_95 : u32 = u32(7) * slot_25;
    var q_43 : Quat_0;
    var origin_20 : vec3<f32>;
    structure_pose_5(slot_25, b_95, &(q_43), &(origin_20));
    var _S1043 : u32 = u32(4) * k_89;
    var c0_7 : vec4<f32> = chunks_0[_S1043];
    var _S1044 : vec4<f32> = chunks_0[_S1043 + u32(3)];
    var centre_3 : vec3<f32> = origin_20 + rotate_0(q_43, c0_7.xyz);
    var inv_mass_9 : f32 = bodies_0[b_95].w;
    var _S1045 : f32;
    if(inv_mass_9 > 0.0f)
    {
        _S1045 = 1.0f / inv_mass_9;
    }
    else
    {
        _S1045 = float_bits_0(u32(2139095040));
    }
    var dt_2 : f32 = params_0.dt_0;
    var _S1046 : Sym_0 = sym_zero_0();
    var wa_0 : Sym_0 = _S1046;
    var _S1047 : vec3<f32> = vec3<f32>(0.0f);
    var fa_0 : vec3<f32> = _S1047;
    var _S1048 : vec4<f32> = vec4<f32>(0.0f);
    var sa_0 : vec4<f32> = _S1048;
    var wb_0 : Sym_0 = _S1046;
    var fb_1 : vec3<f32> = _S1047;
    var sb_4 : vec4<f32> = _S1048;
    var _S1049 : u32 = sort_0[k_89];
    var _S1050 : u32 = sort_0[params_0.chunk_count_0 + u32(1) + k_89];
    var tau_5 : f32 = 0.0f;
    var i_38 : u32 = u32(0);
    loop
    {
        if(i_38 < _S1050)
        {
        }
        else
        {
            break;
        }
        var r_38 : Record_std430_0 = manifolds_0[_S1049 + i_38];
        var _S1051 : vec3<f32> = r_38.impulse_0.xyz;
        var j_21 : f32 = length(_S1051);
        if(j_21 == 0.0f)
        {
            i_38 = i_38 + u32(1);
            continue;
        }
        var m_other_2 : f32 = r_38.other_0.x;
        var m_10 : f32;
        if(isinf_0(_S1045))
        {
            if(isinf_0(m_other_2))
            {
                m_10 = c0_7.w;
            }
            else
            {
                m_10 = m_other_2;
            }
        }
        else
        {
            if(isinf_0(m_other_2))
            {
                m_10 = _S1045;
            }
            else
            {
                m_10 = _S1045 * m_other_2 / (_S1045 + m_other_2);
            }
        }
        var _S1052 : f32 = r_38.impulse_0.w;
        var _S1053 : f32 = min(j_21, 2.0f * m_10 * max(_S1052 - params_0.band_0, 0.0f));
        var rr_0 : vec3<f32> = r_38.point_0.xyz - centre_3;
        var dir_1 : vec3<f32> = _S1051 / vec3<f32>(j_21);
        if(_S1053 < j_21)
        {
            add_load_0(&(wa_0), &(fa_0), &(sa_0), rr_0, dir_1 * vec3<f32>(((j_21 - _S1053) / dt_2)));
        }
        var tau_6 : f32;
        if(_S1053 > 0.0f)
        {
            var _S1054 : f32 = _S1044.y;
            var duration_2 : f32 = hertz_duration_0(m_10, min(r_38.other_0.z, _S1044.z), 1.0f / ((1.0f - _S1054 * _S1054) / _S1044.x + 1.0f / r_38.other_0.y), _S1052);
            add_load_0(&(wb_0), &(fb_1), &(sb_4), rr_0, dir_1 * vec3<f32>((3.14159274101257324f * _S1053 / (2.0f * duration_2))));
            tau_6 = max(tau_5, min(duration_2, dt_2));
        }
        else
        {
            tau_6 = tau_5;
        }
        tau_5 = tau_6;
        i_38 = i_38 + u32(1);
    }
    var from_5 : u32 = frame_parity_0();
    var _S1055 : u32 = w_pulses_0() + _S1043 + u32(2) * from_5;
    var _S1056 : u32 = work_0[_S1055 + u32(1)];
    var _S1057 : u32 = l_pool_0(from_5) + u32(3) * work_0[_S1055];
    var p_30 : u32 = u32(0);
    loop
    {
        if(p_30 < _S1056)
        {
        }
        else
        {
            break;
        }
        var _S1058 : u32 = _S1057 + u32(3) * p_30;
        var bb_0 : vec4<f32> = loads_0[_S1058 + u32(1)];
        var c_32 : vec4<f32> = loads_0[_S1058 + u32(2)];
        var mean_2 : f32 = pulse_mean_0(loads_0[_S1058].x, loads_0[_S1058].y, loads_0[_S1058].z, loads_0[_S1058].w, loads_0[_S1058 + u32(1)].w, dt_2);
        if(mean_2 != 0.0f)
        {
            add_load_0(&(wa_0), &(fa_0), &(sa_0), bb_0.xyz - centre_3, c_32.xyz * vec3<f32>(mean_2));
        }
        p_30 = p_30 + u32(1);
    }
    var wf_1 : Sym_0;
    var flow_total_0 : f32;
    flow_virial_0(k_89, q_43, origin_20, centre_3, &(wf_1), &(flow_total_0));
    var contact_30 : bool;
    if((sa_0.w) > 0.0f)
    {
        contact_30 = true;
    }
    else
    {
        contact_30 = (sb_4.w) > 0.0f;
    }
    var _S1059 : bool;
    if(!contact_30)
    {
        _S1059 = !(flow_total_0 > 0.0f);
    }
    else
    {
        _S1059 = false;
    }
    if(_S1059)
    {
        return;
    }
    var _S1060 : Sym_0 = wf_1;
    var _S1061 : Sym_0 = wf_1;
    var peak_contact_0 : Sym_0;
    var base_7 : Sym_0;
    var peak_3 : Sym_0;
    if(contact_30)
    {
        var bonds_2 : vec4<f32> = bond_centroid_0(k_89, q_43, origin_20, centre_3);
        var _S1062 : Sym_0 = sym_add_0(balanced_0(wa_0, fa_0, sa_0, bonds_2), wf_1);
        var peak_contact_1 : Sym_0 = balanced_0(sym_add_0(wa_0, wb_0), fa_0 + fb_1, sa_0 + sb_4, bonds_2);
        var _S1063 : Sym_0 = sym_add_0(peak_contact_1, wf_1);
        peak_contact_0 = peak_contact_1;
        base_7 = _S1062;
        peak_3 = _S1063;
    }
    else
    {
        peak_contact_0 = _S1046;
        base_7 = _S1060;
        peak_3 = _S1061;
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
    crush_record_0(k_89, crush_two_0(base_7, dt_2 - tau_5, peak_3, tau_5, k_89, crush_rw_0[k_89].x), cause_1);
    return;
}

fn sym_rotated_0( q_44 : Quat_0,  d_36 : vec3<f32>,  o_14 : vec3<f32>) -> Sym_0
{
    var _S1064 : f32 = o_14.x;
    var _S1065 : f32 = o_14.y;
    var _S1066 : f32 = o_14.z;
    var c0_8 : vec3<f32> = rotate_0(q_44, vec3<f32>(1.0f, 0.0f, 0.0f));
    var c1_6 : vec3<f32> = rotate_0(q_44, vec3<f32>(0.0f, 1.0f, 0.0f));
    var c2_7 : vec3<f32> = rotate_0(q_44, vec3<f32>(0.0f, 0.0f, 1.0f));
    var r_39 : mat3x3<f32> = mat3x3<f32>(c0_8.x, c1_6.x, c2_7.x, c0_8.y, c1_6.y, c2_7.y, c0_8.z, c1_6.z, c2_7.z);
    var w_16 : mat3x3<f32> = (((transpose(r_39)) * ((((mat3x3<f32>(d_36.x, _S1064, _S1065, _S1064, d_36.y, _S1066, _S1065, _S1066, d_36.z)) * (r_39))))));
    var out_s_0 : Sym_0;
    out_s_0.d_34 = vec3<f32>(w_16[i32(0)][i32(0)], w_16[i32(1)][i32(1)], w_16[i32(2)][i32(2)]);
    out_s_0.o_13 = vec3<f32>(w_16[i32(0)][i32(1)], w_16[i32(0)][i32(2)], w_16[i32(1)][i32(2)]);
    return out_s_0;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_loads(@builtin(global_invocation_id) id_91 : vec3<u32>)
{
    var k_90 : u32 = id_91.x;
    var _S1067 : bool;
    if(k_90 >= (params_0.chunk_count_0))
    {
        _S1067 = true;
    }
    else
    {
        _S1067 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1067)
    {
        _S1067 = true;
    }
    else
    {
        _S1067 = !crushable_0(k_90);
    }
    if(_S1067)
    {
        _S1067 = true;
    }
    else
    {
        _S1067 = (((crush_flags_0(k_90)) & (u32(1)))) != u32(0);
    }
    if(_S1067)
    {
        return;
    }
    if((crush_0.flow_0) != u32(0))
    {
        crush_loads_flow_0(k_90);
        return;
    }
    var count_7 : u32 = sort_0[params_0.chunk_count_0 + u32(1) + k_90];
    var from_6 : u32 = frame_parity_0();
    var _S1068 : u32 = u32(4) * k_90;
    var _S1069 : u32 = w_pulses_0() + _S1068 + u32(2) * from_6;
    var off_1 : u32 = work_0[_S1069];
    var carried_1 : u32 = work_0[_S1069 + u32(1)];
    if(count_7 == u32(0))
    {
        _S1067 = carried_1 == u32(0);
    }
    else
    {
        _S1067 = false;
    }
    if(_S1067)
    {
        _S1067 = (crush_0.bond_virial_0) == u32(0);
    }
    else
    {
        _S1067 = false;
    }
    if(_S1067)
    {
        return;
    }
    var slot_26 : u32 = body_of_0(k_90);
    var b_96 : u32 = u32(7) * slot_26;
    var q_45 : Quat_0;
    var origin_21 : vec3<f32>;
    structure_pose_6(slot_26, b_96, &(q_45), &(origin_21));
    var c0_9 : vec4<f32> = chunks_0[_S1068];
    var _S1070 : vec4<f32> = chunks_0[_S1068 + u32(3)];
    var centre_4 : vec3<f32> = origin_21 + rotate_0(q_45, c0_9.xyz);
    var inv_mass_10 : f32 = bodies_0[b_96].w;
    var _S1071 : f32;
    if(inv_mass_10 > 0.0f)
    {
        _S1071 = 1.0f / inv_mass_10;
    }
    else
    {
        _S1071 = float_bits_0(u32(2139095040));
    }
    var dt_3 : f32 = params_0.dt_0;
    var _S1072 : Sym_0 = sym_zero_0();
    var wa_1 : Sym_0 = _S1072;
    var _S1073 : vec3<f32> = vec3<f32>(0.0f);
    var fa_1 : vec3<f32> = _S1073;
    var _S1074 : vec4<f32> = vec4<f32>(0.0f);
    var sa_1 : vec4<f32> = _S1074;
    var wb_1 : Sym_0 = _S1072;
    var fb_2 : vec3<f32> = _S1073;
    var sb_5 : vec4<f32> = _S1074;
    var _S1075 : u32 = sort_0[k_90];
    var tau_7 : f32 = 0.0f;
    var i_39 : u32 = u32(0);
    loop
    {
        if(i_39 < count_7)
        {
        }
        else
        {
            break;
        }
        var r_40 : Record_std430_0 = manifolds_0[_S1075 + i_39];
        var _S1076 : vec3<f32> = r_40.impulse_0.xyz;
        var j_22 : f32 = length(_S1076);
        if(j_22 == 0.0f)
        {
            i_39 = i_39 + u32(1);
            continue;
        }
        var m_other_3 : f32 = r_40.other_0.x;
        var m_11 : f32;
        if(isinf_0(_S1071))
        {
            if(isinf_0(m_other_3))
            {
                m_11 = c0_9.w;
            }
            else
            {
                m_11 = m_other_3;
            }
        }
        else
        {
            if(isinf_0(m_other_3))
            {
                m_11 = _S1071;
            }
            else
            {
                m_11 = _S1071 * m_other_3 / (_S1071 + m_other_3);
            }
        }
        var _S1077 : f32 = r_40.impulse_0.w;
        var _S1078 : f32 = min(j_22, 2.0f * m_11 * max(_S1077 - params_0.band_0, 0.0f));
        var rr_1 : vec3<f32> = r_40.point_0.xyz - centre_4;
        var dir_2 : vec3<f32> = _S1076 / vec3<f32>(j_22);
        if(_S1078 < j_22)
        {
            add_load_1(&(wa_1), &(fa_1), &(sa_1), rr_1, dir_2 * vec3<f32>(((j_22 - _S1078) / dt_3)));
        }
        var tau_8 : f32;
        if(_S1078 > 0.0f)
        {
            var _S1079 : f32 = _S1070.y;
            var duration_3 : f32 = hertz_duration_0(m_11, min(r_40.other_0.z, _S1070.z), 1.0f / ((1.0f - _S1079 * _S1079) / _S1070.x + 1.0f / r_40.other_0.y), _S1077);
            add_load_1(&(wb_1), &(fb_2), &(sb_5), rr_1, dir_2 * vec3<f32>((3.14159274101257324f * _S1078 / (2.0f * duration_3))));
            tau_8 = max(tau_7, min(duration_3, dt_3));
        }
        else
        {
            tau_8 = tau_7;
        }
        tau_7 = tau_8;
        i_39 = i_39 + u32(1);
    }
    var _S1080 : u32 = l_pool_0(from_6) + u32(3) * off_1;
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
        var _S1081 : u32 = _S1080 + u32(3) * p_31;
        var bb_1 : vec4<f32> = loads_0[_S1081 + u32(1)];
        var c_33 : vec4<f32> = loads_0[_S1081 + u32(2)];
        var mean_3 : f32 = pulse_mean_0(loads_0[_S1081].x, loads_0[_S1081].y, loads_0[_S1081].z, loads_0[_S1081].w, loads_0[_S1081 + u32(1)].w, dt_3);
        if(mean_3 != 0.0f)
        {
            add_load_1(&(wa_1), &(fa_1), &(sa_1), bb_1.xyz - centre_4, c_33.xyz * vec3<f32>(mean_3));
        }
        p_31 = p_31 + u32(1);
    }
    if((crush_0.bond_virial_0) != u32(0))
    {
        var _S1082 : u32 = u32(2) * k_90;
        var v_21 : Sym_0 = sym_rotated_0(q_45, crush_rw_0[crush_0.r_virial_0 + _S1082].xyz, crush_rw_0[crush_0.r_virial_0 + _S1082 + u32(1)].xyz);
        crush_record_0(k_90, crush_two_0(sym_add_0(wa_1, v_21), dt_3 - tau_7, sym_add_0(sym_add_0(wa_1, wb_1), v_21), tau_7, k_90, crush_rw_0[k_90].x), u32(1));
        return;
    }
    if(!((sa_1.w) > 0.0f))
    {
        _S1067 = !((sb_5.w) > 0.0f);
    }
    else
    {
        _S1067 = false;
    }
    if(_S1067)
    {
        return;
    }
    var bonds_3 : vec4<f32> = bond_centroid_0(k_90, q_45, origin_21, centre_4);
    crush_record_0(k_90, crush_two_0(balanced_0(wa_1, fa_1, sa_1, bonds_3), dt_3 - tau_7, balanced_0(sym_add_0(wa_1, wb_1), fa_1 + fb_2, sa_1 + sb_5, bonds_3), tau_7, k_90, crush_rw_0[k_90].x), u32(1));
    return;
}

fn a_cover_0() -> u32
{
    return a_moved_0() + u32(2) * params_0.ev_moved_cap_0 + params_0.chunk_count_0;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_patch(@builtin(global_invocation_id) id_92 : vec3<u32>)
{
    var b_97 : u32 = id_92.x;
    var _S1083 : bool;
    if(b_97 >= (params_0.body_count_0))
    {
        _S1083 = true;
    }
    else
    {
        _S1083 = (params_0.shot_count_0) == u32(0);
    }
    if(_S1083)
    {
        _S1083 = true;
    }
    else
    {
        _S1083 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1083)
    {
        return;
    }
    var bill_0 : u32 = crush_0.r_bill_0 + u32(4) * b_97;
    var _S1084 : vec4<f32> = vec4<f32>(0.0f);
    crush_rw_0[bill_0] = _S1084;
    var _S1085 : u32 = bill_0 + u32(3);
    crush_rw_0[_S1085] = _S1084;
    var shot_12 : u32;
    var _S1086 : bool = struck_2(b_97, &(shot_12));
    if(!_S1086)
    {
        return;
    }
    var _S1087 : u32 = a_strike_0() + u32(9) * b_97;
    var k_91 : u32 = atomicLoad(&(atom_0[_S1087 + u32(8)]));
    var _S1088 : u32 = atomicLoad(&(atom_0[_S1087 + u32(6)]));
    var t_in_13 : f32 = (bitcast<f32>((_S1088)));
    if(!(t_in_13 <= (params_0.dt_0)))
    {
        _S1083 = true;
    }
    else
    {
        _S1083 = k_91 == u32(4294967295);
    }
    if(_S1083)
    {
        return;
    }
    var st_7 : u32 = strike_at_0(b_97);
    var s0_5 : vec4<f32> = frames_0[st_7];
    var _S1089 : vec3<f32> = frames_0[st_7 + u32(1)].xyz;
    var speed_17 : f32 = length(_S1089);
    var d_37 : vec3<f32> = _S1089 / vec3<f32>(max(speed_17, 9.999999960041972e-13f));
    var info_4 : vec4<f32> = shots_0[u32(5) * shot_12];
    var radius_4 : f32 = shot_lead_0(shot_12, d_37);
    var _S1090 : f32 = max(info_4.z, 0.00100000004749745f);
    var m_imp_1 : f32 = info_4.w;
    var inv_mass_11 : f32 = bodies_0[u32(7) * b_97].w;
    var _S1091 : bool = inv_mass_11 == 0.0f;
    var m_body_2 : f32;
    if(_S1091)
    {
        m_body_2 = 0.0f;
    }
    else
    {
        m_body_2 = 1.0f / inv_mass_11;
    }
    var m_eff_10 : f32;
    if(_S1091)
    {
        m_eff_10 = m_imp_1;
    }
    else
    {
        m_eff_10 = m_imp_1 * m_body_2 / (m_imp_1 + m_body_2);
    }
    var modulus_2 : f32 = 1.0f / (1.0f / shots_0[u32(5) * shot_12 + u32(1)].x + 1.0f / geometry_0[u32(3) * k_91 + u32(1)].w);
    var _S1092 : f32 = max(speed_17, 0.00100000004749745f);
    var tau_9 : f32 = 2.86999988555908203f * pow(m_eff_10 * m_eff_10 / (_S1090 * modulus_2 * modulus_2 * _S1092), 0.20000000298023224f);
    var force_5 : f32 = m_eff_10 * speed_17 / tau_9;
    var contact_31 : vec3<f32> = s0_5.xyz + _S1089 * vec3<f32>(t_in_13) + d_37 * vec3<f32>(radius_4);
    var delta_6 : f32 = pow(15.0f * m_eff_10 * _S1092 * _S1092 / (16.0f * modulus_2 * sqrt(_S1090)), 0.40000000596046448f);
    var a_h_0 : f32 = sqrt(radius_4 * delta_6);
    var p_cap_0 : f32;
    if(crushable_0(k_91))
    {
        p_cap_0 = crush_tab_0[u32(2) * k_91].x;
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
    var _S1093 : f32 = min(radius_4, max(a_h_0, a_p_0));
    var _S1094 : f32 = max(delta_6, radius_4 - sqrt(max(radius_4 * radius_4 - _S1093 * _S1093, 0.0f)));
    crush_rw_0[bill_0 + u32(1)] = vec4<f32>(contact_31, radius_4);
    crush_rw_0[bill_0 + u32(2)] = vec4<f32>(d_37, _S1093);
    crush_rw_0[_S1085] = vec4<f32>(force_5, tau_9, _S1094, f32(k_91 + u32(1)));
    var _S1095 : u32 = a_cover_0() + u32(128) * b_97;
    var s_48 : u32 = u32(0);
    loop
    {
        if(s_48 < u32(64))
        {
        }
        else
        {
            break;
        }
        var _S1096 : u32 = _S1095 + u32(2) * s_48;
        atomicStore(&(atom_0[_S1096]), u32(4294967295));
        atomicStore(&(atom_0[_S1096 + u32(1)]), u32(4294967295));
        s_48 = s_48 + u32(1);
    }
    return;
}

fn cover_patch_0( k_92 : u32,  b_98 : ptr<function, u32>,  p1_0 : ptr<function, vec4<f32>>,  p2_2 : ptr<function, vec4<f32>>) -> bool
{
    (*b_98) = body_of_0(k_92);
    var _S1097 : vec4<f32> = vec4<f32>(0.0f);
    (*p1_0) = _S1097;
    (*p2_2) = _S1097;
    var shot_13 : u32;
    var _S1098 : bool;
    if(!struck_2((*b_98), &(shot_13)))
    {
        _S1098 = true;
    }
    else
    {
        _S1098 = (((crush_flags_0(k_92)) & (u32(1)))) != u32(0);
    }
    if(_S1098)
    {
        return false;
    }
    var bill_1 : u32 = crush_0.r_bill_0 + u32(4) * (*b_98);
    if((crush_rw_0[bill_1 + u32(3)].w) == 0.0f)
    {
        return false;
    }
    (*p1_0) = crush_rw_0[bill_1 + u32(1)];
    (*p2_2) = crush_rw_0[bill_1 + u32(2)];
    return true;
}

fn cover_offset_0( s_49 : u32,  d_38 : vec3<f32>,  a_21 : f32,  rho_0 : ptr<function, f32>) -> vec3<f32>
{
    var ring_2 : u32 = s_49 / u32(8);
    var sector_0 : u32 = s_49 % u32(8);
    (*rho_0) = a_21 * sqrt((f32(ring_2) + 0.5f) / 8.0f);
    var theta_1 : f32 = 6.28318548202514648f * (f32(sector_0) + 0.5f * f32((ring_2 & (u32(1))))) / 8.0f;
    var e_14 : vec3<f32>;
    if((abs(d_38.x)) < 0.57735002040863037f)
    {
        e_14 = vec3<f32>(1.0f, 0.0f, 0.0f);
    }
    else
    {
        if((abs(d_38.y)) < 0.57735002040863037f)
        {
            e_14 = vec3<f32>(0.0f, 1.0f, 0.0f);
        }
        else
        {
            e_14 = vec3<f32>(0.0f, 0.0f, 1.0f);
        }
    }
    var u_18 : vec3<f32> = normalize(cross(d_38, e_14));
    return vec3<f32>((*rho_0)) * (vec3<f32>(cos(theta_1)) * u_18 + vec3<f32>(sin(theta_1)) * cross(d_38, u_18));
}

fn cover_offset_1( s_50 : u32,  d_39 : vec3<f32>,  a_22 : f32,  rho_1 : ptr<function, f32>) -> vec3<f32>
{
    var ring_3 : u32 = s_50 / u32(8);
    var sector_1 : u32 = s_50 % u32(8);
    (*rho_1) = a_22 * sqrt((f32(ring_3) + 0.5f) / 8.0f);
    var theta_2 : f32 = 6.28318548202514648f * (f32(sector_1) + 0.5f * f32((ring_3 & (u32(1))))) / 8.0f;
    var e_15 : vec3<f32>;
    if((abs(d_39.x)) < 0.57735002040863037f)
    {
        e_15 = vec3<f32>(1.0f, 0.0f, 0.0f);
    }
    else
    {
        if((abs(d_39.y)) < 0.57735002040863037f)
        {
            e_15 = vec3<f32>(0.0f, 1.0f, 0.0f);
        }
        else
        {
            e_15 = vec3<f32>(0.0f, 0.0f, 1.0f);
        }
    }
    var u_19 : vec3<f32> = normalize(cross(d_39, e_15));
    return vec3<f32>((*rho_1)) * (vec3<f32>(cos(theta_2)) * u_19 + vec3<f32>(sin(theta_2)) * cross(d_39, u_19));
}

fn cover_depth_0( k_93 : u32,  s_51 : u32,  contact_32 : vec3<f32>,  d_40 : vec3<f32>,  a_23 : f32,  radius_5 : f32) -> f32
{
    var rho_2 : f32;
    var _S1099 : f32 = 2.0f * radius_5;
    var _S1100 : vec3<f32> = contact_32 + cover_offset_0(s_51, d_40, a_23, &(rho_2)) - d_40 * vec3<f32>(_S1099);
    var q_46 : Quat_0;
    var _S1101 : vec3<f32> = chunk_box_world_2(k_93, &(q_46));
    var _S1102 : u32 = u32(3) * k_93;
    var _S1103 : Quat_0 = normalized_0(quat_mul_0(q_46, quat_of_0(geometry_0[_S1102 + u32(2)])));
    var _S1104 : vec3<f32> = geometry_0[_S1102 + u32(1)].xyz;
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
        var e_16 : vec3<f32> = vec3<f32>(0.0f);
        e_16[ax_3] = 1.0f;
        var axis_7 : vec3<f32> = rotate_0(_S1103, e_16);
        var o_15 : f32 = dot(_S1100 - _S1101, axis_7);
        var dv_3 : f32 = dot(d_40, axis_7);
        if((abs(dv_3)) < 9.99999971718068537e-10f)
        {
            if((abs(o_15)) > (_S1104[ax_3]))
            {
                return 1.00000001504746622e+30f;
            }
            ax_3 = ax_3 + u32(1);
            continue;
        }
        var ta_4 : f32 = (- _S1104[ax_3] - o_15) / dv_3;
        var tb_4 : f32 = (_S1104[ax_3] - o_15) / dv_3;
        var _S1105 : f32 = min(t1_4, max(ta_4, tb_4));
        t0_3 = max(t0_3, min(ta_4, tb_4));
        t1_4 = _S1105;
        ax_3 = ax_3 + u32(1);
    }
    var _S1106 : bool;
    if(!(t0_3 <= t1_4))
    {
        _S1106 = true;
    }
    else
    {
        _S1106 = t1_4 < 0.0f;
    }
    if(_S1106)
    {
        return 1.00000001504746622e+30f;
    }
    return t0_3 - _S1099;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_cover(@builtin(global_invocation_id) id_93 : vec3<u32>)
{
    var k_94 : u32 = id_93.x;
    var _S1107 : bool;
    if(k_94 >= (params_0.chunk_count_0))
    {
        _S1107 = true;
    }
    else
    {
        _S1107 = (params_0.shot_count_0) == u32(0);
    }
    if(_S1107)
    {
        _S1107 = true;
    }
    else
    {
        _S1107 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1107)
    {
        return;
    }
    var b_99 : u32;
    var p1_1 : vec4<f32>;
    var p2_3 : vec4<f32>;
    var _S1108 : bool = cover_patch_0(k_94, &(b_99), &(p1_1), &(p2_3));
    if(!_S1108)
    {
        return;
    }
    var _S1109 : u32 = a_cover_0() + u32(128) * b_99;
    var s_52 : u32 = u32(0);
    loop
    {
        if(s_52 < u32(64))
        {
        }
        else
        {
            break;
        }
        var t_23 : f32 = cover_depth_0(k_94, s_52, p1_1.xyz, p2_3.xyz, p2_3.w, p1_1.w);
        if(t_23 < 5.0000000752373311e+29f)
        {
            var _S1110 : u32 = atomicMin(&(atom_0[_S1109 + u32(2) * s_52]), ordered_0(t_23));
        }
        s_52 = s_52 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_claim(@builtin(global_invocation_id) id_94 : vec3<u32>)
{
    var k_95 : u32 = id_94.x;
    var _S1111 : bool;
    if(k_95 >= (params_0.chunk_count_0))
    {
        _S1111 = true;
    }
    else
    {
        _S1111 = (params_0.shot_count_0) == u32(0);
    }
    if(_S1111)
    {
        _S1111 = true;
    }
    else
    {
        _S1111 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1111)
    {
        return;
    }
    var b_100 : u32;
    var p1_2 : vec4<f32>;
    var p2_4 : vec4<f32>;
    var _S1112 : bool = cover_patch_0(k_95, &(b_100), &(p1_2), &(p2_4));
    if(!_S1112)
    {
        return;
    }
    var _S1113 : u32 = a_cover_0() + u32(128) * b_100;
    var s_53 : u32 = u32(0);
    loop
    {
        if(s_53 < u32(64))
        {
        }
        else
        {
            break;
        }
        var _S1114 : u32 = _S1113 + u32(2) * s_53;
        var first_4 : u32 = atomicLoad(&(atom_0[_S1114]));
        if(first_4 == u32(4294967295))
        {
            s_53 = s_53 + u32(1);
            continue;
        }
        var t_24 : f32 = cover_depth_0(k_95, s_53, p1_2.xyz, p2_4.xyz, p2_4.w, p1_2.w);
        if(t_24 < 5.0000000752373311e+29f)
        {
            _S1111 = t_24 <= (unordered_0(first_4) + 0.00009999999747379f);
        }
        else
        {
            _S1111 = false;
        }
        if(_S1111)
        {
            var _S1115 : u32 = atomicMin(&(atom_0[_S1114 + u32(1)]), k_95);
        }
        s_53 = s_53 + u32(1);
    }
    return;
}

fn same_body_0( j_23 : u32,  k_96 : u32) -> bool
{
    return (bitcast<u32>((shots_0[u32(5) * j_23].x))) == (bitcast<u32>((shots_0[u32(5) * k_96].x)));
}

fn lead_of_0( k_97 : u32) -> u32
{
    var j_24 : u32 = u32(0);
    loop
    {
        if(j_24 < k_97)
        {
        }
        else
        {
            break;
        }
        if(same_body_0(j_24, k_97))
        {
            return j_24;
        }
        j_24 = j_24 + u32(1);
    }
    return k_97;
}

fn lead_shot_0( k_98 : u32) -> bool
{
    return (lead_of_0(k_98)) == k_98;
}

fn strike_load_0( k_99 : u32,  slot_27 : u32,  f_22 : vec3<f32>,  at_32 : vec3<f32>,  tau_10 : f32,  budget_0 : f32) -> f32
{
    var _S1116 : bool;
    if(!crushable_0(k_99))
    {
        _S1116 = true;
    }
    else
    {
        _S1116 = (((crush_flags_0(k_99)) & (u32(1)))) != u32(0);
    }
    if(_S1116)
    {
        _S1116 = true;
    }
    else
    {
        _S1116 = !(budget_0 > 0.0f);
    }
    if(_S1116)
    {
        return 0.0f;
    }
    var q_47 : Quat_0;
    var origin_22 : vec3<f32>;
    structure_pose_3(slot_27, u32(7) * slot_27, &(q_47), &(origin_22));
    var centre_5 : vec3<f32> = origin_22 + rotate_0(q_47, chunks_0[u32(4) * k_99].xyz);
    var bonds_4 : vec4<f32> = bond_centroid_0(k_99, q_47, origin_22, centre_5);
    if(!((bonds_4.w) > 0.0f))
    {
        return 0.0f;
    }
    var w_17 : Sym_0 = sym_add_0(sym_outer_0(at_32 - centre_5, f_22), sym_outer_0(bonds_4.xyz, (vec3<f32>(0) - f_22)));
    var before_0 : f32 = crush_rw_0[k_99].x;
    var step_9 : vec4<f32> = crush_two_0(w_17, min(tau_10, params_0.dt_0), w_17, 0.0f, k_99, before_0);
    var _S1117 : u32 = u32(2) * k_99;
    var per_0 : f32 = crush_tab_0[_S1117].w * crush_tab_0[_S1117 + u32(1)].y;
    var energy_2 : f32 = (step_9.x - before_0) * per_0;
    var energy_3 : f32;
    var step_10 : vec4<f32>;
    if(energy_2 > budget_0)
    {
        var d_41 : f32 = before_0 + budget_0 / per_0;
        var _S1118 : f32 = min(d_41, 1.0f);
        var _S1119 : f32 = step_9.y;
        var _S1120 : f32 = step_9.z;
        if(d_41 >= 1.0f)
        {
            energy_3 = 1.0f;
        }
        else
        {
            energy_3 = 0.0f;
        }
        step_10 = vec4<f32>(_S1118, _S1119, _S1120, energy_3);
        energy_3 = budget_0;
    }
    else
    {
        step_10 = step_9;
        energy_3 = energy_2;
    }
    crush_record_0(k_99, step_10, u32(2));
    return energy_3;
}

fn cell_in_0( mask_0 : vec2<u32>,  c_34 : u32) -> bool
{
    return (((((mask_0[c_34 / u32(32)]) >> ((c_34 % u32(32))))) & (u32(1)))) != u32(0);
}

fn strike_crush_body_0( b_101 : u32,  s_54 : u32,  budget_1 : f32) -> f32
{
    var total_1 : u32;
    var _S1121 : bool;
    var bill_2 : u32 = crush_0.r_bill_0 + u32(4) * b_101;
    var _S1122 : u32 = bill_2 + u32(1);
    var p3_1 : vec4<f32> = crush_rw_0[bill_2 + u32(3)];
    var contact_33 : vec3<f32> = crush_rw_0[_S1122].xyz;
    var d_42 : vec3<f32> = crush_rw_0[bill_2 + u32(2)].xyz;
    var _S1123 : f32 = crush_rw_0[bill_2 + u32(2)].w;
    var _S1124 : f32 = crush_rw_0[_S1122].w;
    var _S1125 : u32 = a_cover_0() + u32(128) * b_101;
    var first_5 : f32 = 1.00000001504746622e+30f;
    var c_35 : u32 = u32(0);
    loop
    {
        if(c_35 < u32(64))
        {
        }
        else
        {
            break;
        }
        var _S1126 : u32 = _S1125 + u32(2) * c_35;
        var _S1127 : u32 = atomicLoad(&(atom_0[_S1126 + u32(1)]));
        if(_S1127 == u32(4294967295))
        {
            c_35 = c_35 + u32(1);
            continue;
        }
        var rho_3 : f32;
        var _S1128 : vec3<f32> = cover_offset_1(c_35, d_42, _S1123, &(rho_3));
        var _S1129 : u32 = atomicLoad(&(atom_0[_S1126]));
        first_5 = min(first_5, unordered_0(_S1129) + _S1124 - sqrt(max(_S1124 * _S1124 - rho_3 * rho_3, 0.0f)));
        c_35 = c_35 + u32(1);
    }
    var counted_0 : vec2<u32> = vec2<u32>(u32(0));
    c_35 = u32(0);
    var total_2 : u32 = u32(0);
    loop
    {
        if(c_35 < u32(64))
        {
        }
        else
        {
            break;
        }
        var _S1130 : u32 = _S1125 + u32(2) * c_35;
        var _S1131 : u32 = atomicLoad(&(atom_0[_S1130 + u32(1)]));
        if(_S1131 == u32(4294967295))
        {
            c_35 = c_35 + u32(1);
            continue;
        }
        var rho_4 : f32;
        var _S1132 : vec3<f32> = cover_offset_1(c_35, d_42, _S1123, &(rho_4));
        var _S1133 : u32 = atomicLoad(&(atom_0[_S1130]));
        if((unordered_0(_S1133) + _S1124 - sqrt(max(_S1124 * _S1124 - rho_4 * rho_4, 0.0f)) - first_5) <= (p3_1.z))
        {
            counted_0[c_35 / u32(32)] = ((counted_0[c_35 / u32(32)]) | (((u32(1) << ((c_35 % u32(32)))))));
            total_1 = total_2 + u32(1);
        }
        else
        {
            total_1 = total_2;
        }
        total_2 = total_1;
        c_35 = c_35 + u32(1);
    }
    var _S1134 : vec3<f32> = vec3<f32>(0.0f);
    var energy_4 : f32;
    var point_1 : vec3<f32>;
    if(total_2 == u32(0))
    {
        var energy_5 : f32 = strike_load_0(u32(p3_1.w) - u32(1), b_101, d_42 * vec3<f32>(p3_1.x), contact_33, p3_1.y, budget_1);
        var _S1135 : vec3<f32> = vec3<f32>(energy_5) * contact_33;
        energy_4 = energy_5;
        point_1 = _S1135;
    }
    else
    {
        energy_4 = 0.0f;
        point_1 = _S1134;
    }
    c_35 = u32(0);
    loop
    {
        if(c_35 < u32(64))
        {
        }
        else
        {
            break;
        }
        if(!cell_in_0(counted_0, c_35))
        {
            c_35 = c_35 + u32(1);
            continue;
        }
        var k_100 : u32 = atomicLoad(&(atom_0[_S1125 + u32(2) * c_35 + u32(1)]));
        var seen_0 : bool = false;
        total_1 = u32(0);
        loop
        {
            if(total_1 < c_35)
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
                    var _S1136 : u32 = atomicLoad(&(atom_0[_S1125 + u32(2) * total_1 + u32(1)]));
                    _S1121 = _S1136 == k_100;
                }
                else
                {
                    _S1121 = false;
                }
                seen_0 = _S1121;
            }
            total_1 = total_1 + u32(1);
        }
        if(seen_0)
        {
            c_35 = c_35 + u32(1);
            continue;
        }
        var e_17 : u32 = c_35;
        var at_33 : vec3<f32> = _S1134;
        var n_10 : u32 = u32(0);
        loop
        {
            if(e_17 < u32(64))
            {
            }
            else
            {
                break;
            }
            if(!cell_in_0(counted_0, e_17))
            {
                _S1121 = true;
            }
            else
            {
                var _S1137 : u32 = atomicLoad(&(atom_0[_S1125 + u32(2) * e_17 + u32(1)]));
                _S1121 = _S1137 != k_100;
            }
            if(_S1121)
            {
                e_17 = e_17 + u32(1);
                continue;
            }
            var rho_5 : f32;
            var _S1138 : vec3<f32> = contact_33 + cover_offset_1(e_17, d_42, _S1123, &(rho_5));
            var _S1139 : u32 = atomicLoad(&(atom_0[_S1125 + u32(2) * e_17]));
            var _S1140 : u32 = n_10 + u32(1);
            at_33 = at_33 + (_S1138 + d_42 * vec3<f32>(unordered_0(_S1139)));
            n_10 = _S1140;
            e_17 = e_17 + u32(1);
        }
        var _S1141 : f32 = f32(n_10);
        var at_34 : vec3<f32> = at_33 / vec3<f32>(_S1141);
        var took_0 : f32 = strike_load_0(k_100, b_101, d_42 * vec3<f32>((p3_1.x * _S1141 / f32(total_2))), at_34, p3_1.y, budget_1 - energy_4);
        var point_2 : vec3<f32> = point_1 + vec3<f32>(took_0) * at_34;
        energy_4 = energy_4 + took_0;
        point_1 = point_2;
        c_35 = c_35 + u32(1);
    }
    crush_rw_0[bill_2] = vec4<f32>(energy_4, f32(s_54 + u32(1)), 0.0f, 0.0f);
    if(energy_4 > 0.0f)
    {
        crush_rw_0[_S1122] = vec4<f32>(point_1 / vec3<f32>(energy_4), 0.0f);
    }
    return energy_4;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_strike_crush(@builtin(global_invocation_id) id_95 : vec3<u32>)
{
    var s_55 : u32 = id_95.x;
    var _S1142 : bool;
    if(s_55 >= (params_0.shot_count_0))
    {
        _S1142 = true;
    }
    else
    {
        _S1142 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1142)
    {
        _S1142 = true;
    }
    else
    {
        _S1142 = !lead_shot_0(s_55);
    }
    if(_S1142)
    {
        return;
    }
    var sb_6 : u32 = u32(7) * (bitcast<u32>((shots_0[u32(5) * s_55].x)));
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
    var b_102 : u32 = u32(0);
    loop
    {
        if(b_102 < (params_0.body_count_0))
        {
        }
        else
        {
            break;
        }
        var shot_14 : u32;
        var _S1143 : bool = struck_2(b_102, &(shot_14));
        if(!_S1143)
        {
            _S1142 = true;
        }
        else
        {
            _S1142 = !same_body_0(shot_14, s_55);
        }
        var _S1144 : bool;
        if(_S1142)
        {
            _S1144 = true;
        }
        else
        {
            _S1144 = (crush_rw_0[crush_0.r_bill_0 + u32(4) * b_102 + u32(3)].w) == 0.0f;
        }
        if(_S1144)
        {
            b_102 = b_102 + u32(1);
            continue;
        }
        var _S1145 : f32 = strike_crush_body_0(b_102, shot_14, budget_2);
        budget_2 = budget_2 - _S1145;
        b_102 = b_102 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_bill(@builtin(global_invocation_id) id_96 : vec3<u32>)
{
    var s_56 : u32 = id_96.x;
    var _S1146 : bool;
    if(s_56 >= (params_0.shot_count_0))
    {
        _S1146 = true;
    }
    else
    {
        _S1146 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1146)
    {
        return;
    }
    crush_rw_0[crush_0.r_shot_0 + s_56] = vec4<f32>(0.0f);
    if(!lead_shot_0(s_56))
    {
        return;
    }
    var b_103 : u32 = u32(0);
    var energy_6 : f32 = 0.0f;
    loop
    {
        if(b_103 < (params_0.body_count_0))
        {
        }
        else
        {
            break;
        }
        var bill_3 : vec4<f32> = crush_rw_0[crush_0.r_bill_0 + u32(4) * b_103];
        var _S1147 : f32 = crush_rw_0[crush_0.r_bill_0 + u32(4) * b_103].y;
        if(_S1147 > 0.0f)
        {
            _S1146 = same_body_0(u32(_S1147) - u32(1), s_56);
        }
        else
        {
            _S1146 = false;
        }
        if(_S1146)
        {
            energy_6 = energy_6 + bill_3.x;
        }
        b_103 = b_103 + u32(1);
    }
    if(!(energy_6 > 0.0f))
    {
        return;
    }
    var sb_7 : u32 = u32(7) * (bitcast<u32>((shots_0[u32(5) * s_56].x)));
    var inv_mass_13 : f32 = bodies_0[sb_7].w;
    if(!(inv_mass_13 > 0.0f))
    {
        return;
    }
    var m_12 : f32 = 1.0f / inv_mass_13;
    var v_23 : vec3<f32> = bodies_0[sb_7 + u32(3)].xyz;
    var speed_18 : f32 = length(v_23);
    var j_25 : f32 = m_12 * (speed_18 - sqrt(max(speed_18 * speed_18 - 2.0f * energy_6 / m_12, 0.0f)));
    var _S1148 : bool = speed_18 > 0.0f;
    var _S1149 : vec3<f32>;
    if(_S1148)
    {
        _S1149 = (vec3<f32>(0) - v_23) * vec3<f32>((j_25 / (m_12 * speed_18)));
    }
    else
    {
        _S1149 = vec3<f32>(0.0f);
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
        bodies_0[w_18] = vec4<f32>(bodies_0[w_18].xyz + _S1149, bodies_0[w_18].w);
        region_8 = region_8 + u32(1);
    }
    if(_S1148)
    {
        _S1149 = v_23 * vec3<f32>((j_25 / speed_18));
    }
    else
    {
        _S1149 = vec3<f32>(0.0f);
    }
    crush_rw_0[crush_0.r_shot_0 + s_56] = vec4<f32>(_S1149, energy_6);
    return;
}

fn inverse_rotate_0( q_48 : Quat_0,  v_24 : vec3<f32>) -> vec3<f32>
{
    var c_36 : Quat_0;
    c_36.w_0 = q_48.w_0;
    c_36.x_0 = - q_48.x_0;
    c_36.y_0 = - q_48.y_0;
    c_36.z_0 = - q_48.z_0;
    return rotate_0(c_36, v_24);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_push(@builtin(global_invocation_id) id_97 : vec3<u32>)
{
    var b_104 : u32 = id_97.x;
    var _S1150 : bool;
    if(b_104 >= (params_0.body_count_0))
    {
        _S1150 = true;
    }
    else
    {
        _S1150 = (params_0.shot_count_0) == u32(0);
    }
    if(_S1150)
    {
        _S1150 = true;
    }
    else
    {
        _S1150 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1150)
    {
        return;
    }
    var _S1151 : u32 = u32(4) * b_104;
    var bill_4 : vec4<f32> = crush_rw_0[crush_0.r_bill_0 + _S1151];
    var _S1152 : f32 = crush_rw_0[crush_0.r_bill_0 + _S1151].x;
    if(!(_S1152 > 0.0f))
    {
        return;
    }
    var paid_0 : vec4<f32> = crush_rw_0[crush_0.r_shot_0 + lead_of_0(u32(bill_4.y) - u32(1))];
    var bw_0 : u32 = u32(7) * b_104;
    var inv_mass_14 : f32 = bodies_0[bw_0].w;
    var _S1153 : f32 = crush_rw_0[crush_0.r_shot_0 + lead_of_0(u32(bill_4.y) - u32(1))].w;
    if(!(_S1153 > 0.0f))
    {
        _S1150 = true;
    }
    else
    {
        _S1150 = inv_mass_14 == 0.0f;
    }
    if(_S1150)
    {
        return;
    }
    var j_26 : vec3<f32> = paid_0.xyz * vec3<f32>((_S1152 / _S1153));
    var o_16 : Quat_0 = quat_of_0(bodies_0[bw_0 + u32(1)]);
    var _S1154 : vec3<f32> = rotate_0(o_16, bodies_0[bw_0 + u32(2)].xyz * inverse_rotate_0(o_16, cross(to_rubble_0(crush_rw_0[crush_0.r_bill_0 + _S1151 + u32(1)].xyz) - bodies_0[bw_0].xyz, j_26)));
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
        var _S1155 : u32 = w_19 + u32(3);
        bodies_0[_S1155] = vec4<f32>(bodies_0[_S1155].xyz + j_26 * vec3<f32>(inv_mass_14), bodies_0[_S1155].w);
        var _S1156 : u32 = w_19 + u32(4);
        bodies_0[_S1156] = vec4<f32>(bodies_0[_S1156].xyz + _S1154, bodies_0[_S1156].w);
        region_9 = region_9 + u32(1);
    }
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_crush_bonds_gate(@builtin(global_invocation_id) id_98 : vec3<u32>)
{
    var run_2 : bool;
    if((crush_0.enabled_0) != u32(0))
    {
        var _S1157 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(24)]));
        run_2 = _S1157 != u32(0);
    }
    else
    {
        run_2 = false;
    }
    atomicStore(&(atom_0[a_counters_0() + u32(24)]), u32(0));
    var _S1158 : u32;
    if(run_2)
    {
        var _S1159 : u32 = groups_of_0(params_0.bond_count_0, u32(64));
        _S1158 = _S1159;
    }
    else
    {
        _S1158 = u32(0);
    }
    set_args_0(u32(32), _S1158);
    if(run_2)
    {
        var _S1160 : u32 = groups_of_0(params_0.chunk_count_0, u32(64));
        _S1158 = _S1160;
    }
    else
    {
        _S1158 = u32(0);
    }
    set_args_0(u32(33), _S1158);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_bonds(@builtin(global_invocation_id) id_99 : vec3<u32>)
{
    var i_40 : u32 = id_99.x;
    var _S1161 : bool;
    if(i_40 >= (params_0.bond_count_0))
    {
        _S1161 = true;
    }
    else
    {
        _S1161 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1161)
    {
        _S1161 = true;
    }
    else
    {
        _S1161 = work_0[w_alive_0() + i_40] == u32(0);
    }
    if(_S1161)
    {
        return;
    }
    var bond_19 : vec4<u32> = bonds_0[i_40];
    var _S1162 : u32 = bond_19.x;
    if((((((bitcast<u32>((crush_rw_0[_S1162].w))) | ((bitcast<u32>((crush_rw_0[bond_19.y].w)))))) & (u32(2)))) == u32(0))
    {
        return;
    }
    work_0[w_alive_0() + i_40] = u32(0);
    var _S1163 : u32 = atomicOr(&(atom_0[a_dirty_0() + body_of_0(_S1162)]), u32(1));
    var _S1164 : u32 = a_counters_0();
    var _S1165 : u32 = atomicAdd(&(atom_0[_S1164]), u32(1));
    var _S1166 : u32 = atomicAdd(&(atom_0[_S1164 + u32(1)]), u32(1));
    event_broken_0(i_40);
    return;
}

fn crush_pieces_0( k_101 : u32) -> u32
{
    if((crush_0.mode_1) == u32(1))
    {
        return crush_0.fragments_0;
    }
    if((crush_0.mode_1) == u32(2))
    {
        return u32(crush_tab_0[u32(2) * k_101 + u32(1)].w + 0.5f);
    }
    return u32(0);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_mark(@builtin(global_invocation_id) id_100 : vec3<u32>)
{
    var c_37 : u32 = id_100.x;
    var _S1167 : bool;
    if(c_37 >= (params_0.chunk_count_0))
    {
        _S1167 = true;
    }
    else
    {
        _S1167 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1167)
    {
        return;
    }
    var now_0 : u32;
    if((((crush_flags_0(c_37)) & (u32(2)))) != u32(0))
    {
        now_0 = u32(1);
    }
    else
    {
        now_0 = u32(0);
    }
    var _S1168 : bool = now_0 != u32(0);
    if(_S1168)
    {
        now_0 = (u32(1048576) | ((crush_pieces_0(c_37))));
    }
    else
    {
        now_0 = u32(0);
    }
    work_0[w_new_0() + c_37] = now_0;
    if(_S1168)
    {
        var _S1169 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(10)]), u32(1));
    }
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_crush_gate(@builtin(global_invocation_id) id_101 : vec3<u32>)
{
    var run_3 : bool;
    if((crush_0.enabled_0) != u32(0))
    {
        var _S1170 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(10)]));
        run_3 = _S1170 != u32(0);
    }
    else
    {
        run_3 = false;
    }
    var _S1171 : u32 = a_counters_0();
    atomicStore(&(atom_0[_S1171 + u32(10)]), u32(0));
    atomicStore(&(atom_0[_S1171 + u32(7)]), u32(0));
    var _S1172 : u32;
    if(run_3)
    {
        var _S1173 : u32 = groups_of_0(params_0.chunk_count_0, u32(64));
        _S1172 = _S1173;
    }
    else
    {
        _S1172 = u32(0);
    }
    set_args_0(u32(14), _S1172);
    if(run_3)
    {
        var _S1174 : u32 = groups_of_0(params_0.chunk_count_0, u32(1024));
        _S1172 = _S1174;
    }
    else
    {
        _S1172 = u32(0);
    }
    set_args_0(u32(15), _S1172);
    var _S1175 : i32;
    if(run_3)
    {
        _S1175 = i32(1);
    }
    else
    {
        _S1175 = i32(0);
    }
    set_args_0(u32(16), u32(_S1175));
    return;
}

fn write_body_0( slot_28 : u32,  pos_1 : vec3<f32>,  inv_mass_15 : f32,  orientation_1 : Quat_0,  inv_inertia_1 : vec3<f32>,  flags_3 : u32,  v_25 : vec3<f32>,  w_20 : vec3<f32>)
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
        var b_105 : u32 = u32(7) * (slot_28 + region_10 * params_0.max_bodies_0);
        bodies_0[b_105] = vec4<f32>(pos_1, inv_mass_15);
        bodies_0[b_105 + u32(1)] = quat_vec_0(orientation_1);
        bodies_0[b_105 + u32(2)] = vec4<f32>(inv_inertia_1, (bitcast<f32>(((flags_3 | (u32(131072)))))));
        bodies_0[b_105 + u32(3)] = vec4<f32>(v_25, 0.0f);
        bodies_0[b_105 + u32(4)] = vec4<f32>(w_20, (bitcast<f32>((frame_step_0()))));
        bodies_0[b_105 + u32(5)] = vec4<f32>(0.0f);
        bodies_0[b_105 + u32(6)] = vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f);
        region_10 = region_10 + u32(1);
    }
    return;
}

fn crush_particle_spot_0( k_102 : u32,  i_41 : u32) -> vec3<f32>
{
    var h_8 : u32 = ((k_102 * u32(2654435761)) ^ ((i_41 * u32(2246822519))));
    var h_9 : u32 = ((h_8 ^ (((h_8 >> (u32(15))))))) * u32(739982445);
    var h_10 : u32 = ((h_9 ^ (((h_9 >> (u32(12))))))) * u32(695872825);
    var h_11 : u32 = (h_10 ^ (((h_10 >> (u32(15))))));
    return vec3<f32>(f32((h_11 & (u32(1023)))), f32((((h_11 >> (u32(10)))) & (u32(1023)))), f32(((h_11 * u32(2654435761) + u32(2135587861)) & (u32(1023))))) / vec3<f32>(511.5f) - vec3<f32>(1.0f);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_crush_apply(@builtin(global_invocation_id) id_102 : vec3<u32>)
{
    var k_103 : u32 = id_102.x;
    var _S1176 : bool;
    if(k_103 >= (params_0.chunk_count_0))
    {
        _S1176 = true;
    }
    else
    {
        _S1176 = (crush_0.enabled_0) == u32(0);
    }
    if(_S1176)
    {
        return;
    }
    var cs_0 : vec4<f32> = crush_rw_0[k_103];
    var flags_4 : u32 = (bitcast<u32>((crush_rw_0[k_103].w)));
    if(((flags_4 & (u32(2)))) == u32(0))
    {
        return;
    }
    crush_rw_0[k_103] = vec4<f32>(cs_0.xyz, (bitcast<f32>(((flags_4 & (u32(4294967293)))))));
    var slot_29 : u32 = body_of_0(k_103);
    var bw_1 : u32 = u32(7) * slot_29;
    var b0_2 : vec4<f32> = bodies_0[bw_1];
    var orientation_2 : Quat_0 = quat_of_0(bodies_0[bw_1 + u32(1)]);
    var v_26 : vec3<f32> = bodies_0[bw_1 + u32(3)].xyz;
    var w_21 : vec3<f32> = bodies_0[bw_1 + u32(4)].xyz;
    var _S1177 : u32 = u32(4) * k_103;
    var mass_2 : f32 = chunks_0[_S1177].w;
    var volume_1 : f32 = crush_tab_0[u32(2) * k_103 + u32(1)].y;
    var scanned_0 : u32 = work_0[w_rank_0() + k_103];
    var rank_0 : u32 = work_0[w_rank_0() + k_103] / u32(1048576);
    var pieces_0 : u32 = crush_pieces_0(k_103);
    if(rank_0 >= (crush_0.max_events_0))
    {
        var _S1178 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(32));
    }
    var _S1179 : vec3<f32> = vec3<f32>(0.0f);
    if((crush_0.mode_1) == u32(1))
    {
        _S1176 = (crush_0.fragments_0) > u32(0);
    }
    else
    {
        _S1176 = false;
    }
    var first_6 : u32;
    var n_11 : u32;
    var i_42 : u32;
    var half_3 : vec3<f32>;
    if(_S1176)
    {
        var _S1180 : u32 = a_counters_0();
        var _S1181 : u32 = atomicLoad(&(atom_0[_S1180 + u32(8)]));
        var base_8 : u32 = _S1181 + ((scanned_0 & (u32(1048575))));
        if((base_8 + crush_0.fragments_0) > (crush_0.pool_size_0))
        {
            var _S1182 : u32 = atomicOr(&(atom_0[_S1180 + u32(3)]), u32(16));
            first_6 = u32(4294967295);
        }
        else
        {
            first_6 = base_8;
        }
        var q_49 : Quat_0;
        var origin_23 : vec3<f32>;
        structure_pose_6(slot_29, bw_1, &(q_49), &(origin_23));
        var _S1183 : vec3<f32> = origin_23 + rotate_0(q_49, chunks_0[_S1177].xyz);
        var _S1184 : u32 = u32(3) * k_103;
        var box_0 : Quat_0 = normalized_0(quat_mul_0(q_49, quat_of_0(geometry_0[_S1184 + u32(2)])));
        var h_12 : vec3<f32> = geometry_0[_S1184 + u32(1)].xyz;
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
                _S1176 = (cell_0.x) >= (cell_0.z);
            }
            else
            {
                _S1176 = false;
            }
            if(_S1176)
            {
                i_42 = u32(0);
            }
            else
            {
                if((cell_0.y) >= (cell_0.z))
                {
                    i_42 = u32(1);
                }
                else
                {
                    i_42 = u32(2);
                }
            }
            g_2[i_42] = g_2[i_42] * u32(2);
            cell_0[i_42] = cell_0[i_42] * 0.5f;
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
        var _S1185 : f32 = half_4.y;
        var _S1186 : f32 = _S1185 * _S1185;
        var _S1187 : f32 = half_4.z;
        var _S1188 : f32 = _S1187 * _S1187;
        var _S1189 : f32 = half_4.x;
        var _S1190 : f32 = _S1189 * _S1189;
        var inertia_2 : vec3<f32> = vec3<f32>((mf_0 / 3.0f)) * vec3<f32>(_S1186 + _S1188, _S1190 + _S1188, _S1190 + _S1186);
        var _S1191 : vec3<f32> = vec3<f32>(1.0f / inertia_2.x, 1.0f / inertia_2.y, 1.0f / inertia_2.z);
        var _S1192 : Quat_0 = rot_to_rubble_0(box_0);
        var _S1193 : f32 = chunks_0[_S1177 + u32(3)].x;
        var _S1194 : f32 = min(_S1189, min(_S1185, _S1187));
        i_42 = u32(0);
        loop
        {
            if(i_42 < (crush_0.fragments_0))
            {
                _S1176 = first_6 != u32(4294967295);
            }
            else
            {
                _S1176 = false;
            }
            if(_S1176)
            {
            }
            else
            {
                break;
            }
            var _S1195 : u32 = i_42 % g_2.x;
            var _S1196 : u32 = i_42 / g_2.x;
            var _S1197 : u32 = _S1196 % g_2.y;
            var _S1198 : u32 = i_42 / (g_2.x * g_2.y);
            var x_12 : vec3<f32> = to_rubble_0(_S1183 + rotate_0(box_0, (vec3<f32>(0) - h_12) + cell_0 * (vec3<f32>(2.0f) * vec3<f32>(vec3<u32>(_S1195, _S1197, _S1198)) + vec3<f32>(1.0f))));
            var entry_11 : vec4<f32> = crush_tab_0[crush_0.t_pool_0 + first_6 + i_42];
            var fs_0 : u32 = (bitcast<u32>((entry_11.x)));
            var fc_3 : u32 = (bitcast<u32>((entry_11.y)));
            write_body_0(fs_0, x_12, 1.0f / mf_0, _S1192, _S1191, u32(9), v_26 + cross(w_21, x_12 - b0_2.xyz), w_21);
            var _S1199 : u32 = u32(4) * fc_3;
            var _S1200 : u32 = _S1199 + u32(1);
            colliders_0[_S1200] = vec4<f32>(0.0f, 0.0f, 0.0f, colliders_0[_S1200].w);
            colliders_0[_S1199 + u32(2)] = vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f);
            colliders_0[_S1199 + u32(3)] = vec4<f32>(half_4, length(half_4));
            var _S1201 : u32 = u32(2) * fc_3;
            collider_info_0[_S1201] = vec4<u32>(u32(4294967295), fs_0, u32(2), collider_info_0[_S1201].w);
            collider_info_0[_S1201 + u32(1)] = vec4<u32>((bitcast<u32>((mf_0))), (bitcast<u32>((_S1193))), (bitcast<u32>((_S1194))), u32(0));
            i_42 = i_42 + u32(1);
        }
        half_3 = half_4;
    }
    else
    {
        first_6 = u32(4294967295);
        half_3 = _S1179;
    }
    if((crush_0.mode_1) == u32(2))
    {
        _S1176 = pieces_0 > u32(0);
    }
    else
    {
        _S1176 = false;
    }
    if(_S1176)
    {
        var _S1202 : u32 = a_counters_0();
        var _S1203 : u32 = atomicLoad(&(atom_0[_S1202 + u32(8)]));
        var base_9 : u32 = _S1203 + ((scanned_0 & (u32(1048575))));
        if((base_9 + pieces_0) > (crush_0.pool_size_0))
        {
            var _S1204 : u32 = atomicOr(&(atom_0[_S1202 + u32(3)]), u32(16));
        }
        else
        {
            first_6 = base_9;
        }
        var q_50 : Quat_0;
        var origin_24 : vec3<f32>;
        structure_pose_6(slot_29, bw_1, &(q_50), &(origin_24));
        var _S1205 : vec3<f32> = origin_24 + rotate_0(q_50, chunks_0[_S1177].xyz);
        var _S1206 : u32 = u32(3) * k_103;
        var _S1207 : Quat_0 = normalized_0(quat_mul_0(q_50, quat_of_0(geometry_0[_S1206 + u32(2)])));
        var h_13 : vec3<f32> = geometry_0[_S1206 + u32(1)].xyz;
        var _S1208 : f32 = f32(pieces_0);
        var _S1209 : f32 = max(pow(0.75f * volume_1 / (3.14159274101257324f * _S1208), 0.3333333432674408f), 0.0020000000949949f);
        var _S1210 : vec3<f32> = vec3<f32>(_S1209, _S1209, _S1209);
        var _S1211 : f32 = mass_2 / _S1208;
        var _S1212 : f32 = chunks_0[_S1177 + u32(3)].x;
        var _S1213 : vec3<f32> = max(h_13 - vec3<f32>(_S1209), vec3<f32>(0.25f) * h_13);
        i_42 = u32(0);
        var mean_4 : vec3<f32> = _S1179;
        loop
        {
            if(i_42 < pieces_0)
            {
            }
            else
            {
                break;
            }
            var mean_5 : vec3<f32> = mean_4 + crush_particle_spot_0(k_103, i_42);
            i_42 = i_42 + u32(1);
            mean_4 = mean_5;
        }
        var mean_6 : vec3<f32> = mean_4 / vec3<f32>(_S1208);
        i_42 = u32(0);
        loop
        {
            if(i_42 < pieces_0)
            {
                _S1176 = first_6 != u32(4294967295);
            }
            else
            {
                _S1176 = false;
            }
            if(_S1176)
            {
            }
            else
            {
                break;
            }
            var x_13 : vec3<f32> = to_rubble_0(_S1205 + rotate_0(_S1207, _S1213 * (crush_particle_spot_0(k_103, i_42) - mean_6)));
            var entry_12 : vec4<f32> = crush_tab_0[crush_0.t_pool_0 + first_6 + i_42];
            var fs_1 : u32 = (bitcast<u32>((entry_12.x)));
            var fc_4 : u32 = (bitcast<u32>((entry_12.y)));
            var _S1214 : f32 = 1.0f / _S1211;
            const _S1215 : vec4<f32> = vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f);
            var _S1216 : Quat_0 = quat_of_0(_S1215);
            if((crush_0.particle_ccd_0) != u32(0))
            {
                n_11 = u32(33024);
            }
            else
            {
                n_11 = u32(0);
            }
            write_body_0(fs_1, x_13, _S1214, _S1216, _S1179, (u32(9) | (n_11)), v_26 + cross(w_21, x_13 - b0_2.xyz), _S1179);
            var _S1217 : u32 = u32(4) * fc_4;
            var _S1218 : u32 = _S1217 + u32(1);
            colliders_0[_S1218] = vec4<f32>(0.0f, 0.0f, 0.0f, colliders_0[_S1218].w);
            colliders_0[_S1217 + u32(2)] = _S1215;
            colliders_0[_S1217 + u32(3)] = vec4<f32>(_S1209, 0.0f, 0.0f, _S1209);
            var _S1219 : u32 = u32(2) * fc_4;
            collider_info_0[_S1219] = vec4<u32>(u32(4294967295), fs_1, u32(2), collider_info_0[_S1219].w);
            collider_info_0[_S1219 + u32(1)] = vec4<u32>((bitcast<u32>((_S1211))), (bitcast<u32>((_S1212))), (bitcast<u32>((_S1209))), u32(0));
            i_42 = i_42 + u32(1);
        }
        half_3 = _S1210;
    }
    if(rank_0 < (crush_0.max_events_0))
    {
        var ev_0 : u32 = crush_0.r_events_0 + u32(6) * rank_0;
        crush_rw_0[ev_0] = vec4<f32>((bitcast<f32>((k_103))), (bitcast<f32>((first_6))), (bitcast<f32>(((flags_4 >> (u32(4)))))), cs_0.x);
        crush_rw_0[ev_0 + u32(1)] = vec4<f32>(b0_2.xyz, mass_2);
        crush_rw_0[ev_0 + u32(2)] = quat_vec_0(orientation_2);
        crush_rw_0[ev_0 + u32(3)] = vec4<f32>(v_26, cs_0.y);
        crush_rw_0[ev_0 + u32(4)] = vec4<f32>(w_21, cs_0.z);
        crush_rw_0[ev_0 + u32(5)] = vec4<f32>(half_3, volume_1);
    }
    write_body_0(slot_29, vec3<f32>(f32(slot_29 % u32(1024)) * crush_0.park_step_0, crush_0.park_y_0, f32(slot_29 / u32(1024)) * crush_0.park_step_0), 0.0f, orientation_2, _S1179, u32(0), _S1179, _S1179);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_crush_end(@builtin(global_invocation_id) id_103 : vec3<u32>)
{
    var total_3 : u32 = work_0[scan_new_blocks_0() + (params_0.chunk_count_0 + u32(1023)) / u32(1024)];
    var events_0 : u32 = work_0[scan_new_blocks_0() + (params_0.chunk_count_0 + u32(1023)) / u32(1024)] / u32(1048576);
    var _S1220 : u32 = a_counters_0();
    atomicStore(&(atom_0[_S1220 + u32(7)]), events_0);
    var _S1221 : u32 = atomicAdd(&(atom_0[_S1220 + u32(9)]), events_0);
    var _S1222 : u32 = atomicAdd(&(atom_0[_S1220 + u32(8)]), (total_3 & (u32(1048575))));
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
fn fr_host_dirty(@builtin(global_invocation_id) id_104 : vec3<u32>)
{
    var i_43 : u32 = id_104.x;
    var _S1223 : u32 = atomicLoad(&(atom_0[h_base_0() + u32(1)]));
    if(i_43 >= _S1223)
    {
        return;
    }
    var c_38 : u32 = atomicLoad(&(atom_0[h_dirty_0() + i_43]));
    if(!live_0(c_38))
    {
        return;
    }
    var _S1224 : u32 = atomicOr(&(atom_0[a_dirty_0() + body_of_0(c_38)]), u32(1));
    var _S1225 : u32 = atomicAdd(&(atom_0[a_counters_0()]), u32(1));
    return;
}

fn h_loads_0() -> u32
{
    return h_dirty_0() + params_0.chunk_count_0;
}

fn h_float_0( at_35 : u32) -> f32
{
    var _S1226 : u32 = atomicLoad(&(atom_0[at_35]));
    return (bitcast<f32>((_S1226)));
}

fn h_load_0( at_36 : u32) -> vec3<f32>
{
    var _S1227 : f32 = h_float_0(at_36);
    var _S1228 : f32 = h_float_0(at_36 + u32(1));
    var _S1229 : f32 = h_float_0(at_36 + u32(2));
    return vec3<f32>(_S1227, _S1228, _S1229);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_host_loads(@builtin(global_invocation_id) id_105 : vec3<u32>)
{
    var k_104 : u32 = id_105.x;
    if(!live_0(k_104))
    {
        return;
    }
    var at_37 : u32 = h_loads_0() + u32(8) * k_104;
    var f_23 : vec3<f32> = h_load_0(at_37);
    var m_13 : vec3<f32> = h_load_0(at_37 + u32(4));
    var _S1230 : vec3<f32> = vec3<f32>(0.0f);
    var _S1231 : bool;
    if((all((f_23 == _S1230))))
    {
        _S1231 = (all((m_13 == _S1230)));
    }
    else
    {
        _S1231 = false;
    }
    if(_S1231)
    {
        return;
    }
    var total_4 : vec3<f32> = loads_0[k_104].yzw + f_23;
    var lp_on_0 : bool = (params_0.load_model_0) == u32(1);
    var lf_1 : vec4<f32>;
    if(lp_on_0)
    {
        lf_1 = loads_0[l_vec_0() + u32(2) * k_104];
    }
    else
    {
        lf_1 = vec4<f32>(0.0f);
    }
    var lm_1 : vec4<f32>;
    if(lp_on_0)
    {
        lm_1 = loads_0[l_vec_0() + u32(2) * k_104 + u32(1)];
    }
    else
    {
        lm_1 = vec4<f32>(0.0f);
    }
    loads_0[k_104] = vec4<f32>(length(total_4), total_4);
    if(lp_on_0)
    {
        var _S1232 : u32 = l_vec_0() + u32(2) * k_104;
        loads_0[_S1232] = vec4<f32>(lf_1.xyz + f_23, lf_1.w);
        loads_0[_S1232 + u32(1)] = vec4<f32>(lm_1.xyz + m_13, lm_1.w);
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
fn fr_host_cut(@builtin(global_invocation_id) id_106 : vec3<u32>)
{
    var i_44 : u32 = id_106.x;
    var _S1233 : u32 = h_base_0();
    var _S1234 : u32 = atomicLoad(&(atom_0[_S1233 + u32(8)]));
    if(i_44 >= _S1234)
    {
        return;
    }
    var b_106 : u32 = atomicLoad(&(atom_0[h_cut_0() + i_44]));
    var _S1235 : bool;
    if(b_106 >= (params_0.bond_count_0))
    {
        _S1235 = true;
    }
    else
    {
        _S1235 = work_0[w_alive_0() + b_106] == u32(0);
    }
    if(_S1235)
    {
        return;
    }
    work_0[w_alive_0() + b_106] = u32(0);
    var _S1236 : u32 = atomicOr(&(atom_0[a_dirty_0() + body_of_0(bonds_0[b_106].x)]), u32(1));
    var _S1237 : u32 = a_counters_0();
    var _S1238 : u32 = atomicAdd(&(atom_0[_S1237]), u32(1));
    var _S1239 : u32 = atomicAdd(&(atom_0[_S1237 + u32(1)]), u32(1));
    event_broken_0(b_106);
    var _S1240 : u32 = atomicAdd(&(atom_0[_S1233 + u32(9)]), u32(1));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_host_park(@builtin(global_invocation_id) id_107 : vec3<u32>)
{
    var i_45 : u32 = id_107.x;
    var _S1241 : u32 = h_base_0();
    var _S1242 : u32 = atomicLoad(&(atom_0[_S1241]));
    if(i_45 >= _S1242)
    {
        return;
    }
    var c_39 : u32 = atomicLoad(&(atom_0[h_removed_0() + i_45]));
    if(!live_0(c_39))
    {
        return;
    }
    var slot_30 : u32 = body_of_0(c_39);
    var orientation_3 : Quat_0 = quat_of_0(bodies_0[u32(7) * slot_30 + u32(1)]);
    var step_11 : f32 = h_float_0(_S1241 + u32(4));
    var _S1243 : f32 = f32(slot_30 % u32(1024)) * step_11;
    var _S1244 : f32 = h_float_0(_S1241 + u32(3));
    var _S1245 : vec3<f32> = vec3<f32>(0.0f);
    write_body_0(slot_30, vec3<f32>(_S1243, _S1244, f32(slot_30 / u32(1024)) * step_11), 0.0f, orientation_3, _S1245, u32(0), _S1245, _S1245);
    var _S1246 : u32 = atomicAdd(&(atom_0[_S1241 + u32(6)]), u32(1));
    return;
}

fn h_add64_0( at_38 : u32,  value_6 : f32,  scale_13 : f32)
{
    var x_14 : f32 = round(value_6 * scale_13);
    if(!((abs(x_14)) < 1.073741824e+09f))
    {
        var _S1247 : u32 = atomicOr(&(atom_0[h_base_0() + u32(7)]), u32(1));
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
    var _S1248 : u32;
    if(v_27 < i32(0))
    {
        _S1248 = u32(4294967295);
    }
    else
    {
        _S1248 = u32(0);
    }
    var hi_9 : u32 = _S1248 + carry_2;
    if(hi_9 != u32(0))
    {
        var _S1249 : u32 = atomicAdd(&(atom_0[at_38 + u32(1)]), hi_9);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_host_sum(@builtin(global_invocation_id) id_108 : vec3<u32>)
{
    var k_105 : u32 = id_108.x;
    if(!live_0(k_105))
    {
        return;
    }
    var at_39 : u32 = h_loads_0() + u32(8) * k_105;
    var f_24 : vec3<f32> = h_load_0(at_39);
    var m_14 : vec3<f32> = h_load_0(at_39 + u32(4));
    var _S1250 : vec3<f32> = vec3<f32>(0.0f);
    var _S1251 : bool;
    if((all((f_24 == _S1250))))
    {
        _S1251 = (all((m_14 == _S1250)));
    }
    else
    {
        _S1251 = false;
    }
    if(_S1251)
    {
        return;
    }
    var slot_31 : u32 = body_of_0(k_105);
    var b_107 : u32 = u32(7) * slot_31;
    if(!((bodies_0[b_107].w) > 0.0f))
    {
        return;
    }
    var q_51 : Quat_0;
    var origin_25 : vec3<f32>;
    structure_pose_6(slot_31, b_107, &(q_51), &(origin_25));
    var _S1252 : vec3<f32> = cross(origin_25 + rotate_0(q_51, chunks_0[u32(4) * k_105].xyz) - from_rubble_0(bodies_0[b_107].xyz), f_24) + m_14;
    var _S1253 : f32 = h_float_0(h_base_0() + u32(5));
    var _S1254 : u32 = h_sums_0() + u32(12) * slot_31;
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
        var _S1255 : u32 = u32(2) * a_24;
        h_add64_0(_S1254 + _S1255, f_24[a_24], _S1253);
        h_add64_0(_S1254 + u32(6) + _S1255, _S1252[a_24], _S1253);
        a_24 = a_24 + u32(1);
    }
    return;
}

fn h_read64_0( at_40 : u32,  scale_14 : f32) -> f32
{
    var _S1256 : u32 = atomicLoad(&(atom_0[at_40 + u32(1)]));
    var hi_10 : i32 = (bitcast<i32>((_S1256)));
    var lo_10 : u32 = atomicLoad(&(atom_0[at_40]));
    return (f32(hi_10) * 4.294967296e+09f + f32(lo_10)) / scale_14;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_host_apply(@builtin(global_invocation_id) id_109 : vec3<u32>)
{
    var slot_32 : u32 = id_109.x;
    if(slot_32 >= (params_0.body_count_0))
    {
        return;
    }
    var s_57 : u32 = h_sums_0() + u32(12) * slot_32;
    var scale_15 : f32 = h_float_0(h_base_0() + u32(5));
    var _S1257 : f32 = h_read64_0(s_57, scale_15);
    var _S1258 : f32 = h_read64_0(s_57 + u32(2), scale_15);
    var _S1259 : f32 = h_read64_0(s_57 + u32(4), scale_15);
    var f_25 : vec3<f32> = vec3<f32>(_S1257, _S1258, _S1259);
    var _S1260 : f32 = h_read64_0(s_57 + u32(6), scale_15);
    var _S1261 : f32 = h_read64_0(s_57 + u32(8), scale_15);
    var _S1262 : f32 = h_read64_0(s_57 + u32(10), scale_15);
    var t_25 : vec3<f32> = vec3<f32>(_S1260, _S1261, _S1262);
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
        atomicStore(&(atom_0[s_57 + w_22]), u32(0));
        w_22 = w_22 + u32(1);
    }
    var _S1263 : vec3<f32> = vec3<f32>(0.0f);
    var _S1264 : bool;
    if((all((f_25 == _S1263))))
    {
        _S1264 = (all((t_25 == _S1263)));
    }
    else
    {
        _S1264 = false;
    }
    if(_S1264)
    {
        return;
    }
    var b_108 : u32 = u32(7) * slot_32;
    var _S1265 : f32 = bodies_0[b_108].w;
    if(!(_S1265 > 0.0f))
    {
        return;
    }
    var q_52 : Quat_0 = quat_of_0(bodies_0[b_108 + u32(1)]);
    var b4_0 : vec4<f32> = bodies_0[b_108 + u32(4)];
    var _S1266 : vec3<f32> = bodies_0[b_108 + u32(3)].xyz + to_rubble_0(f_25) * vec3<f32>((_S1265 * params_0.dt_0));
    var _S1267 : vec3<f32> = bodies_0[b_108 + u32(2)].xyz;
    var _S1268 : vec3<f32> = bodies_0[b_108 + u32(4)].xyz + rotate_0(q_52, _S1267 * inverse_rotate_0(q_52, to_rubble_0(t_25))) * vec3<f32>(params_0.dt_0);
    var _S1269 : u32 = ((((bitcast<u32>((bodies_0[b_108 + u32(2)].w))) & (u32(4294967291)))) | (u32(8)));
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
        var r_41 : u32 = u32(7) * (slot_32 + region_11 * params_0.max_bodies_0);
        bodies_0[r_41 + u32(2)] = vec4<f32>(_S1267, (bitcast<f32>((_S1269))));
        bodies_0[r_41 + u32(3)] = vec4<f32>(_S1266, 0.0f);
        bodies_0[r_41 + u32(4)] = vec4<f32>(_S1268, b4_0.w);
        region_11 = region_11 + u32(1);
    }
    return;
}

fn a_sw_0( w_23 : u32) -> u32
{
    return params_0.sw_atom_0 + w_23;
}

fn a_sw_cols_0() -> u32
{
    return a_sw_0(u32(16404));
}

fn a_sw_obs_0() -> u32
{
    return a_sw_cols_0() + u32(128);
}

fn a_sw_col_0( c_40 : u32) -> u32
{
    return a_sw_0(u32(21652)) + c_40;
}

fn a_sw_mover_0( b_109 : u32) -> u32
{
    return a_sw_col_0(params_0.sw_colliders_0) + b_109;
}

fn a_sw_still_0( i_46 : u32) -> u32
{
    return a_sw_0(u32(21652)) - u32(4096) + i_46;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_clear(@builtin(global_invocation_id) id_110 : vec3<u32>)
{
    var i_47 : u32 = id_110.x;
    if(i_47 < u32(128))
    {
        var _S1270 : u32 = a_sw_cols_0() + i_47;
        var co_8 : u32 = atomicLoad(&(atom_0[_S1270]));
        var _S1271 : u32 = a_sw_obs_0() + i_47;
        var ob_8 : u32 = atomicLoad(&(atom_0[_S1271]));
        if(co_8 != u32(0))
        {
            atomicStore(&(atom_0[a_sw_col_0(co_8 - u32(1))]), u32(0));
        }
        if(ob_8 != u32(0))
        {
            atomicStore(&(atom_0[a_sw_mover_0(ob_8 - u32(1))]), u32(0));
        }
        atomicStore(&(atom_0[_S1270]), u32(0));
        atomicStore(&(atom_0[_S1271]), u32(0));
    }
    if(i_47 < u32(4096))
    {
        var _S1272 : u32 = a_sw_still_0(i_47);
        var still_0 : u32 = atomicLoad(&(atom_0[_S1272]));
        if(still_0 != u32(0))
        {
            var _S1273 : u32 = u32(7) * (still_0 - u32(1)) + u32(2);
            bodies_0[_S1273][i32(3)] = (bitcast<f32>((((bitcast<u32>((bodies_0[_S1273].w))) & (u32(4294901759))))));
        }
        atomicStore(&(atom_0[_S1272]), u32(0));
    }
    var _S1274 : bool;
    if(i_47 < u32(16404))
    {
        _S1274 = i_47 != u32(15);
    }
    else
    {
        _S1274 = false;
    }
    if(_S1274)
    {
        _S1274 = true;
    }
    else
    {
        if(i_47 >= u32(16660))
        {
            _S1274 = i_47 < u32(17556);
        }
        else
        {
            _S1274 = false;
        }
    }
    if(_S1274)
    {
        atomicStore(&(atom_0[a_sw_0(i_47)]), u32(0));
    }
    if(i_47 < u32(4))
    {
        sw_0[i_47] = vec4<f32>(0.0f);
    }
    return;
}

fn sw_claim_0( map_0 : u32,  list_0 : u32,  head_0 : u32,  id_111 : u32,  room_2 : u32)
{
    var _S1275 : u32 = atomicExchange(&(atom_0[map_0]), u32(1));
    if(_S1275 != u32(0))
    {
        return;
    }
    var i_48 : u32 = atomicAdd(&(atom_0[a_sw_0(head_0)]), u32(1));
    if(i_48 < room_2)
    {
        atomicStore(&(atom_0[list_0 + i_48]), id_111 + u32(1));
    }
    else
    {
        atomicStore(&(atom_0[map_0]), u32(0));
        var _S1276 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(512));
    }
    return;
}

fn a_sw_slot_0( s_58 : u32) -> u32
{
    return a_sw_mover_0(params_0.max_bodies_0) + s_58;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_find(@builtin(global_invocation_id) id_112 : vec3<u32>)
{
    var r_42 : u32 = id_112.x;
    if(r_42 >= (cs_rows_0()))
    {
        return;
    }
    var side_11 : u32 = u32(0);
    loop
    {
        if(side_11 < u32(2))
        {
        }
        else
        {
            break;
        }
        var k_106 : u32;
        var s_59 : u32;
        var ob_9 : u32;
        var co_9 : u32;
        var p_32 : vec3<f32>;
        var u_20 : vec3<f32>;
        var v_28 : f32;
        var m_eff_11 : f32;
        var t_in_14 : f32;
        var _S1277 : bool = cs_side_1(r_42, side_11, &(k_106), &(s_59), &(ob_9), &(co_9), &(p_32), &(u_20), &(v_28), &(m_eff_11), &(t_in_14));
        if(!_S1277)
        {
            side_11 = side_11 + u32(1);
            continue;
        }
        if((collider_info_0[u32(2) * co_9].x) >= (params_0.chunk_count_0))
        {
            sw_claim_0(a_sw_col_0(co_9), a_sw_cols_0(), u32(0), co_9, u32(128));
            sw_claim_0(a_sw_mover_0(ob_9), a_sw_obs_0(), u32(1), ob_9, u32(128));
        }
        var _S1278 : u32 = atomicExchange(&(atom_0[a_sw_slot_0(s_59)]), u32(1));
        if(_S1278 == u32(0))
        {
            atomicStore(&(atom_0[a_cs_0(s_59) + u32(1)]), k_106 + u32(1));
            var _S1279 : u32 = a_counters_0();
            var _S1280 : u32 = atomicAdd(&(atom_0[_S1279 + u32(16)]), u32(1));
            var i_49 : u32 = atomicAdd(&(atom_0[a_sw_0(u32(2))]), u32(1));
            if(i_49 >= u32(4096))
            {
                var _S1281 : u32 = atomicOr(&(atom_0[_S1279 + u32(3)]), u32(512));
            }
            atomicStore(&(atom_0[a_sw_slot_0(s_59)]), min(i_49, u32(4095)) + u32(1));
        }
        var _S1282 : u32 = atomicMax(&(atom_0[a_sw_0(u32(4))]), ~(bitcast<u32>((t_in_14))));
        side_11 = side_11 + u32(1);
    }
    return;
}

fn sw_engine_pairs_0() -> u32
{
    return min(engine_scratch_0[u32(5225)], u32(131072));
}

fn sw_rank_0( list_1 : u32,  id_113 : u32) -> u32
{
    var i_50 : u32 = u32(0);
    var n_12 : u32 = u32(0);
    loop
    {
        if(i_50 < u32(128))
        {
        }
        else
        {
            break;
        }
        var x_15 : u32 = atomicLoad(&(atom_0[list_1 + i_50]));
        var _S1283 : bool;
        if(x_15 != u32(0))
        {
            _S1283 = (x_15 - u32(1)) < id_113;
        }
        else
        {
            _S1283 = false;
        }
        if(_S1283)
        {
            n_12 = n_12 + u32(1);
        }
        i_50 = i_50 + u32(1);
    }
    return n_12;
}

fn sw_small_turn_0( w_24 : vec3<f32>) -> Quat_0
{
    return normalized_0(quat_of_0(vec4<f32>(vec3<f32>(0.5f) * w_24, 1.0f)));
}

struct SwMotion_0
{
     u_21 : vec3<f32>,
     q_53 : Quat_0,
     v_29 : vec3<f32>,
     w_25 : vec3<f32>,
     t_26 : f32,
     far_0 : f32,
};

fn sw_store_0( at_41 : u32,  m_15 : SwMotion_0)
{
    sw_0[at_41] = vec4<f32>(m_15.u_21, m_15.t_26);
    sw_0[at_41 + u32(1)] = quat_vec_0(m_15.q_53);
    sw_0[at_41 + u32(2)] = vec4<f32>(m_15.v_29, m_15.far_0);
    sw_0[at_41 + u32(3)] = vec4<f32>(m_15.w_25, 0.0f);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_strikers(@builtin(global_invocation_id) id_114 : vec3<u32>)
{
    var i_51 : u32 = id_114.x;
    if(i_51 >= u32(128))
    {
        return;
    }
    var _S1284 : u32 = atomicLoad(&(atom_0[a_sw_0(u32(4))]));
    var t0_4 : f32 = (bitcast<f32>((~_S1284)));
    var h_14 : f32 = params_0.sw_h_0;
    var _S1285 : f32 = 6.0f * params_0.sw_h_0;
    var end_2 : f32 = t0_4 + _S1285 * min(ceil(max(params_0.sw_span_0, params_0.dt_0 - t0_4) / _S1285), f32(params_0.sw_steps_0 / u32(6)));
    if(i_51 == u32(0))
    {
        sw_0[i32(0)] = vec4<f32>(h_14, t0_4, end_2, min(end_2 - 0.5f * h_14, params_0.dt_0));
        var _S1286 : u32 = atomicLoad(&(atom_0[a_sw_0(u32(1))]));
        sw_0[i32(1)] = vec4<f32>(0.0f, (bitcast<f32>((min(_S1286, u32(128))))), 0.0f, 0.0f);
        var _S1287 : u32 = groups_of_0(sw_engine_pairs_0(), u32(64));
        set_args_0(u32(39), _S1287);
    }
    var _S1288 : u32 = a_sw_cols_0();
    var co_10 : u32 = atomicLoad(&(atom_0[_S1288 + i_51]));
    if(co_10 != u32(0))
    {
        var co_11 : u32 = co_10 - u32(1);
        var _S1289 : u32 = sw_rank_0(_S1288, co_11);
        var at_42 : u32 = sw_shape_0(_S1289);
        var _S1290 : u32 = u32(4) * co_11;
        var head_1 : vec4<u32> = (bitcast<vec4<u32>>((colliders_0[_S1290])));
        var size_1 : vec4<f32> = colliders_0[_S1290 + u32(3)];
        var b_110 : vec4<f32> = (bitcast<vec4<f32>>((collider_info_0[u32(2) * co_11 + u32(1)])));
        sw_0[at_42] = vec4<f32>(colliders_0[_S1290 + u32(1)].xyz, colliders_0[_S1290 + u32(3)].x);
        sw_0[at_42 + u32(1)] = colliders_0[_S1290 + u32(2)];
        var _S1291 : u32 = head_1.y;
        sw_0[at_42 + u32(2)] = vec4<f32>(size_1.xyz, (bitcast<f32>((_S1291))));
        var _S1292 : u32 = sw_rank_0(a_sw_obs_0(), head_1.x);
        sw_0[at_42 + u32(3)] = vec4<f32>((bitcast<f32>((_S1292))), b_110.y, 0.0f, 0.0f);
        var _S1293 : bool;
        if(_S1291 != u32(0))
        {
            _S1293 = _S1291 != u32(2);
        }
        else
        {
            _S1293 = false;
        }
        if(_S1293)
        {
            var _S1294 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(1024));
        }
        var _S1295 : u32 = sw_rank_0(_S1288, co_11);
        atomicStore(&(atom_0[a_sw_col_0(co_11)]), _S1295 + u32(1));
    }
    var _S1296 : u32 = a_sw_obs_0();
    var ob_10 : u32 = atomicLoad(&(atom_0[_S1296 + i_51]));
    if(ob_10 != u32(0))
    {
        var ob_11 : u32 = ob_10 - u32(1);
        var _S1297 : u32 = sw_rank_0(_S1296, ob_11);
        var at_43 : u32 = sw_mover_0(_S1297);
        var from_7 : u32 = u32(7) * ob_11;
        var inv_5 : vec3<f32> = bodies_0[from_7 + u32(2)].xyz;
        var v_30 : vec3<f32> = from_rubble_0(bodies_0[from_7 + u32(3)].xyz);
        var w_26 : vec3<f32> = from_rubble_0(bodies_0[from_7 + u32(4)].xyz);
        sw_0[at_43] = vec4<f32>(from_rubble_0(bodies_0[from_7].xyz), bodies_0[from_7].w);
        sw_0[at_43 + u32(1)] = vec4<f32>(inv_5, (bitcast<f32>((ob_11))));
        sw_0[at_43 + u32(2)] = quat_vec_0(rot_from_rubble_0(quat_of_0(bodies_0[from_7 + u32(1)])));
        sw_0[at_43 + u32(3)] = vec4<f32>(v_30, 0.0f);
        var m_16 : SwMotion_0;
        var _S1298 : f32 = t0_4 - h_14;
        var _S1299 : vec3<f32> = vec3<f32>(_S1298);
        m_16.u_21 = v_30 * _S1299;
        m_16.q_53 = sw_small_turn_0(w_26 * _S1299);
        m_16.v_29 = v_30;
        m_16.w_25 = w_26;
        m_16.t_26 = _S1298;
        sw_store_0(at_43 + u32(4), m_16);
        sw_store_0(at_43 + u32(8), m_16);
        var _S1300 : vec3<f32> = vec3<f32>(t0_4);
        sw_0[at_43 + u32(12)] = vec4<f32>(v_30 * _S1300, 0.0f);
        sw_0[at_43 + u32(13)] = quat_vec_0(sw_small_turn_0(w_26 * _S1300));
    }
    return;
}

fn a_sw_mask_0( i_52 : u32) -> u32
{
    return a_sw_0(u32(16) + u32(4) * i_52);
}

fn a_sw_mu_0() -> u32
{
    return a_sw_obs_0() + u32(128);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_mask(@builtin(global_invocation_id) id_115 : vec3<u32>)
{
    var r_43 : u32 = id_115.x;
    if(r_43 >= (cs_rows_0()))
    {
        return;
    }
    var side_12 : u32 = u32(0);
    loop
    {
        if(side_12 < u32(2))
        {
        }
        else
        {
            break;
        }
        var k_107 : u32;
        var s_60 : u32;
        var ob_12 : u32;
        var co_12 : u32;
        var p_33 : vec3<f32>;
        var u_22 : vec3<f32>;
        var v_31 : f32;
        var m_eff_12 : f32;
        var t_in_15 : f32;
        var _S1301 : bool = cs_side_1(r_43, side_12, &(k_107), &(s_60), &(ob_12), &(co_12), &(p_33), &(u_22), &(v_31), &(m_eff_12), &(t_in_15));
        if(!_S1301)
        {
            side_12 = side_12 + u32(1);
            continue;
        }
        var shape_0 : u32 = atomicLoad(&(atom_0[a_sw_col_0(co_12)]));
        var slot_33 : u32 = atomicLoad(&(atom_0[a_sw_slot_0(s_60)]));
        var _S1302 : bool;
        if(shape_0 == u32(0))
        {
            _S1302 = true;
        }
        else
        {
            _S1302 = slot_33 == u32(0);
        }
        if(_S1302)
        {
            side_12 = side_12 + u32(1);
            continue;
        }
        var shape_1 : u32 = shape_0 - u32(1);
        var _S1303 : u32 = (u32(1) << ((shape_1 % u32(32))));
        var _S1304 : u32 = atomicOr(&(atom_0[a_sw_mask_0(slot_33 - u32(1)) + shape_1 / u32(32)]), _S1303);
        var _S1305 : u32 = atomicOr(&(atom_0[a_sw_mask_0(u32(4096)) + shape_1 / u32(32)]), _S1303);
        var _S1306 : u32 = atomicMax(&(atom_0[a_sw_mu_0() + shape_1]), (bitcast<u32>((max(engine_contacts_0[cs_row_0(r_43) + u32(3)].w, 0.0f)))));
        side_12 = side_12 + u32(1);
    }
    return;
}

fn sw_extent_0( at_44 : u32) -> f32
{
    var r_44 : vec4<f32> = sw_0[at_44 + u32(2)];
    var _S1307 : f32;
    if((bitcast<u32>((sw_0[at_44 + u32(2)].w))) == u32(0))
    {
        _S1307 = sw_0[at_44].w;
    }
    else
    {
        _S1307 = length(r_44.xyz);
    }
    return _S1307;
}

fn sw_take_0( s_61 : u32,  k_108 : u32) -> bool
{
    var _S1308 : u32 = atomicOr(&(atom_0[a_sw_slot_0(s_61)]), u32(1073741824));
    if(_S1308 != u32(0))
    {
        return false;
    }
    var _S1309 : u32 = a_cs_0(s_61);
    atomicStore(&(atom_0[_S1309 + u32(1)]), k_108 + u32(1));
    var _S1310 : u32 = atomicExchange(&(atom_0[_S1309 + u32(8)]), u32(1));
    if(_S1310 == u32(0))
    {
        var _S1311 : u32 = w_cs_bodies_0();
        var _S1312 : u32 = atomicAdd(&(atom_0[a_counters_0() + u32(18)]), u32(1));
        work_0[_S1311 + _S1312] = s_61;
    }
    return true;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_path(@builtin(global_invocation_id) id_116 : vec3<u32>)
{
    var i_53 : u32 = id_116.x;
    if(i_53 >= (sw_engine_pairs_0()))
    {
        return;
    }
    var _S1313 : u32 = u32(66668) + u32(2) * i_53;
    var _S1314 : u32 = engine_scratch_0[_S1313];
    var _S1315 : u32 = engine_scratch_0[_S1313 + u32(1)];
    var side_13 : u32 = u32(0);
    loop
    {
        if(side_13 < u32(2))
        {
        }
        else
        {
            break;
        }
        var _S1316 : bool = side_13 == u32(0);
        var _S1317 : u32;
        if(_S1316)
        {
            _S1317 = _S1315;
        }
        else
        {
            _S1317 = _S1314;
        }
        var shape_2 : u32 = atomicLoad(&(atom_0[a_sw_col_0(_S1317)]));
        var cm_2 : u32;
        if(_S1316)
        {
            cm_2 = _S1314;
        }
        else
        {
            cm_2 = _S1315;
        }
        var k_109 : u32 = collider_info_0[u32(2) * cm_2].x;
        var _S1318 : bool;
        if(shape_2 == u32(0))
        {
            _S1318 = true;
        }
        else
        {
            _S1318 = k_109 >= (params_0.chunk_count_0);
        }
        if(_S1318)
        {
            side_13 = side_13 + u32(1);
            continue;
        }
        var s_62 : u32 = body_of_0(k_109);
        var b_111 : u32 = u32(7) * s_62;
        var at_45 : u32 = sw_shape_0(shape_2 - u32(1));
        var mover_0 : u32 = sw_mover_0((bitcast<u32>((sw_0[at_45 + u32(3)].x))));
        var from_8 : vec3<f32> = sw_0[mover_0].xyz + rotate_0(quat_of_0(sw_0[mover_0 + u32(2)]), sw_0[at_45].xyz);
        var _S1319 : vec3<f32> = sw_0[mover_0 + u32(3)].xyz;
        var _S1320 : vec3<f32>;
        if((bodies_0[b_111].w) > 0.0f)
        {
            _S1320 = from_rubble_0(bodies_0[b_111 + u32(3)].xyz);
        }
        else
        {
            _S1320 = vec3<f32>(0.0f);
        }
        var to_3 : vec3<f32> = from_rubble_0(bodies_0[b_111].xyz + rotate_0(quat_of_0(bodies_0[b_111 + u32(1)]), colliders_0[u32(4) * cm_2 + u32(1)].xyz)) - from_8;
        var path_2 : vec3<f32> = (_S1319 - _S1320) * vec3<f32>(sw_0[i32(0)].z);
        if((length(to_3 - path_2 * vec3<f32>(clamp(dot(to_3, path_2) / max(dot(path_2, path_2), 9.99999968265522539e-21f), 0.0f, 1.0f)))) <= (sw_extent_0(at_45) + length(geometry_0[u32(3) * k_109 + u32(1)].xyz)))
        {
            var _S1321 : bool = sw_take_0(s_62, k_109);
        }
        side_13 = side_13 + u32(1);
    }
    return;
}

fn sw_between_0( r_45 : u32,  row_5 : ptr<function, u32>,  k_110 : ptr<function, vec2<u32>>) -> bool
{
    (*k_110) = vec2<u32>(u32(4294967295));
    (*row_5) = cs_row_0(r_45);
    if(r_45 >= (cs_rows_0()))
    {
        return false;
    }
    var ids_5 : vec4<u32> = (bitcast<vec4<u32>>((engine_contacts_0[(*row_5)])));
    if((ids_5.w) == u32(0))
    {
        return false;
    }
    var _S1322 : u32 = collider_info_0[u32(2) * ids_5.x].x;
    (*k_110) = vec2<u32>(_S1322, collider_info_0[u32(2) * ids_5.y].x);
    var _S1323 : bool;
    if(_S1322 < (params_0.chunk_count_0))
    {
        _S1323 = ((*k_110).y) < (params_0.chunk_count_0);
    }
    else
    {
        _S1323 = false;
    }
    if(_S1323)
    {
        _S1323 = (body_of_0((*k_110).x)) != (body_of_0((*k_110).y));
    }
    else
    {
        _S1323 = false;
    }
    return _S1323;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_reach(@builtin(global_invocation_id) id_117 : vec3<u32>)
{
    var row_6 : u32;
    var k_111 : vec2<u32>;
    var _S1324 : bool = sw_between_0(id_117.x, &(row_6), &(k_111));
    if(!_S1324)
    {
        return;
    }
    var side_14 : u32 = u32(0);
    loop
    {
        if(side_14 < u32(2))
        {
        }
        else
        {
            break;
        }
        var _S1325 : u32 = atomicLoad(&(atom_0[a_sw_slot_0(body_of_0(k_111[side_14]))]));
        if(((_S1325 & (u32(3221225471)))) != u32(0))
        {
            var _S1326 : bool = sw_take_0(body_of_0(k_111[u32(1) - side_14]), k_111[u32(1) - side_14]);
        }
        side_14 = side_14 + u32(1);
    }
    return;
}

struct SwBox_0
{
     c_41 : vec3<f32>,
     half_5 : vec3<f32>,
     q_54 : Quat_0,
     v_32 : vec3<f32>,
};

fn sw_box_0( k_112 : u32) -> SwBox_0
{
    var s_63 : u32 = body_of_0(k_112);
    var b_112 : u32 = u32(7) * s_63;
    var q_55 : Quat_0;
    var origin_26 : vec3<f32>;
    structure_pose_2(s_63, b_112, &(q_55), &(origin_26));
    var x_16 : SwBox_0;
    var _S1327 : u32 = u32(3) * k_112;
    x_16.c_41 = origin_26 + rotate_0(q_55, geometry_0[_S1327].xyz);
    x_16.half_5 = geometry_0[_S1327 + u32(1)].xyz;
    x_16.q_54 = quat_mul_0(q_55, quat_of_0(geometry_0[_S1327 + u32(2)]));
    var _S1328 : vec3<f32>;
    if((bodies_0[b_112].w) > 0.0f)
    {
        _S1328 = from_rubble_0(bodies_0[b_112 + u32(3)].xyz);
    }
    else
    {
        _S1328 = vec3<f32>(0.0f);
    }
    x_16.v_32 = _S1328;
    return x_16;
}

fn sw_tile_room_0() -> u32
{
    return max(u32(64), (params_0.sw_pieces_0 + u32(96) - u32(1)) / u32(96));
}

fn sw_side_0( e_18 : u32) -> u32
{
    return sw_piece_0(params_0.sw_pieces_0) + u32(13) * e_18;
}

fn sw_tile_mover_0( t_27 : u32,  m_17 : u32) -> u32
{
    var _S1329 : u32;
    if(t_27 == u32(0))
    {
        _S1329 = sw_mover_0(m_17) + u32(8);
    }
    else
    {
        _S1329 = sw_side_0(params_0.sw_sides_0) + u32(4) * (u32(128) * t_27 + m_17);
    }
    return _S1329;
}

fn sw_known_0( n_13 : u32) -> u32
{
    return sw_tile_mover_0(sw_tile_room_0(), u32(0)) + u32(2) * n_13;
}

fn sw_beyond_0( n_14 : u32) -> u32
{
    return sw_known_0(params_0.sw_sides_0) + u32(4) * n_14;
}

fn sw_key_at_0( i_54 : u32) -> u32
{
    return sw_beyond_0(u32(0)) + i_54 / u32(4);
}

fn sw_spread_0( x_17 : u32) -> u32
{
    var _S1330 : u32 = (x_17 & (u32(1023)));
    var _S1331 : u32 = (((_S1330 | (((_S1330 << (u32(16))))))) & (u32(50331903)));
    var _S1332 : u32 = (((_S1331 | (((_S1331 << (u32(8))))))) & (u32(50393103)));
    var _S1333 : u32 = (((_S1332 | (((_S1332 << (u32(4))))))) & (u32(51130563)));
    return (((_S1333 | (((_S1333 << (u32(2))))))) & (u32(153391689)));
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_key(@builtin(global_invocation_id) id_118 : vec3<u32>)
{
    var i_55 : u32 = id_118.x;
    var _S1334 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(19)]));
    var _S1335 : bool;
    if(i_55 >= _S1334)
    {
        _S1335 = true;
    }
    else
    {
        _S1335 = i_55 >= (params_0.sw_pieces_0);
    }
    if(_S1335)
    {
        return;
    }
    var _S1336 : vec3<i32> = vec3<i32>(floor(sw_box_0(work_0[w_cs_list_0() + i_55]).c_41 / vec3<f32>(0.05000000074505806f)));
    sw_0[sw_key_at_0(i_55)][i_55 % u32(4)] = (bitcast<f32>((((((sw_spread_0(u32(_S1336.x))) | ((((sw_spread_0(u32(_S1336.y))) << (u32(1))))))) | ((((sw_spread_0(u32(_S1336.z))) << (u32(2)))))))));
    return;
}

fn a_sw_rep_0( s_64 : u32) -> u32
{
    return a_sw_slot_0(params_0.body_count_0) + s_64;
}

fn a_sw_sum_0( j_27 : u32) -> u32
{
    return a_sw_rep_0(params_0.body_count_0) + u32(36) * j_27;
}

fn a_sw_list_0( n_15 : u32) -> u32
{
    return a_sw_sum_0(params_0.sw_pieces_0) + n_15;
}

fn a_sw_tile_0( t_28 : u32) -> u32
{
    return a_sw_list_0(params_0.sw_sides_0) + u32(10) * t_28;
}

fn a_sw_other_0( i_56 : u32) -> u32
{
    return a_sw_tile_0(sw_tile_room_0()) + i_56;
}

fn sw_seen_words_0() -> u32
{
    return params_0.sw_pieces_0 / u32(32) + u32(1);
}

fn a_sw_seen_0( t_29 : u32,  j_28 : u32) -> u32
{
    return a_sw_other_0(params_0.sw_sides_0) + t_29 * sw_seen_words_0() + ((j_28 >> (u32(5))));
}

fn a_sw_out_0( j_29 : u32,  copy_1 : u32) -> u32
{
    return a_sw_seen_0(sw_tile_room_0(), u32(0)) + u32(16) * (u32(2) * j_29 + copy_1);
}

fn a_sw_chunk_0( j_30 : u32) -> u32
{
    return a_sw_out_0(j_30, u32(1)) + u32(15);
}

fn load_fixed_0( _S1337 : u32) -> vec4<f32>
{
    return sw_0[_S1337];
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_index(@builtin(global_invocation_id) id_119 : vec3<u32>)
{
    var i_57 : u32 = id_119.x;
    var n_16 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(19)]));
    if(i_57 == u32(0))
    {
        set_args_0(u32(36), min(n_16, params_0.sw_pieces_0));
    }
    if(i_57 >= n_16)
    {
        return;
    }
    var k_113 : u32 = work_0[w_cs_list_0() + i_57];
    var j_31 : u32;
    if(n_16 <= (params_0.sw_pieces_0))
    {
        var _S1338 : u32 = (bitcast<u32>((sw_0[sw_key_at_0(i_57)][i_57 % u32(4)])));
        var x_18 : u32 = u32(0);
        j_31 = u32(0);
        loop
        {
            if(x_18 < n_16)
            {
            }
            else
            {
                break;
            }
            var _S1339 : vec4<u32> = (bitcast<vec4<u32>>((load_fixed_0(sw_key_at_0(x_18)))));
            var y_4 : u32 = u32(0);
            loop
            {
                if(y_4 < (min(n_16 - x_18, u32(4))))
                {
                }
                else
                {
                    break;
                }
                var _S1340 : u32 = y_4;
                var _S1341 : bool;
                if((_S1339[y_4]) < _S1338)
                {
                    _S1341 = true;
                }
                else
                {
                    if((_S1339[_S1340]) == _S1338)
                    {
                        _S1341 = (x_18 + y_4) < i_57;
                    }
                    else
                    {
                        _S1341 = false;
                    }
                }
                var _S1342 : u32;
                if(_S1341)
                {
                    _S1342 = u32(1);
                }
                else
                {
                    _S1342 = u32(0);
                }
                var j_32 : u32 = j_31 + _S1342;
                y_4 = y_4 + u32(1);
                j_31 = j_32;
            }
            x_18 = x_18 + u32(4);
        }
    }
    else
    {
        j_31 = i_57;
    }
    work_0[w_carry_0() + k_113] = j_31 + u32(1);
    if(j_31 < (params_0.sw_pieces_0))
    {
        atomicStore(&(atom_0[a_sw_chunk_0(j_31)]), k_113);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_touches(@builtin(global_invocation_id) id_120 : vec3<u32>)
{
    var _S1343 : u32 = id_120.x;
    var row_7 : u32;
    var k_114 : vec2<u32>;
    var _S1344 : bool = sw_between_0(_S1343, &(row_7), &(k_114));
    if(!_S1344)
    {
        return;
    }
    var _S1345 : u32 = w_carry_0();
    var _S1346 : u32 = work_0[_S1345 + k_114.x];
    var _S1347 : u32 = work_0[_S1345 + k_114.y];
    var j_33 : vec2<u32> = vec2<u32>(work_0[_S1345 + k_114.x], work_0[_S1345 + k_114.y]);
    var _S1348 : bool;
    if(work_0[_S1345 + k_114.x] == u32(0))
    {
        _S1348 = true;
    }
    else
    {
        _S1348 = _S1347 == u32(0);
    }
    if(_S1348)
    {
        _S1348 = true;
    }
    else
    {
        _S1348 = (max(_S1346, _S1347)) > (params_0.sw_pieces_0);
    }
    if(_S1348)
    {
        return;
    }
    var _S1349 : u32 = atomicAdd(&(atom_0[a_sw_sum_0(_S1346 - u32(1)) + u32(36) - u32(2)]), u32(1));
    var _S1350 : u32 = atomicAdd(&(atom_0[a_sw_sum_0(_S1347 - u32(1)) + u32(36) - u32(2)]), u32(1));
    var side_15 : u32 = u32(0);
    loop
    {
        if(side_15 < u32(2))
        {
        }
        else
        {
            break;
        }
        var chunk_0 : u32;
        var s_65 : u32;
        var ob_13 : u32;
        var co_13 : u32;
        var p_34 : vec3<f32>;
        var u_23 : vec3<f32>;
        var v_33 : f32;
        var m_eff_13 : f32;
        var t_in_16 : f32;
        var _S1351 : bool = cs_side_1(_S1343, side_15, &(chunk_0), &(s_65), &(ob_13), &(co_13), &(p_34), &(u_23), &(v_33), &(m_eff_13), &(t_in_16));
        if(!_S1351)
        {
            _S1348 = true;
        }
        else
        {
            _S1348 = (length(bodies_0[u32(7) * ob_13 + u32(3)].xyz)) < (0.49000000953674316f * v_33);
        }
        if(_S1348)
        {
            side_15 = side_15 + u32(1);
            continue;
        }
        var i_58 : u32 = j_33[u32(1) - side_15] - u32(1);
        var _S1352 : u32 = atomicExchange(&(atom_0[a_sw_sum_0(i_58) + u32(36) - u32(5)]), u32(1));
        if(_S1352 == u32(0))
        {
            var _S1353 : u32 = atomicAdd(&(atom_0[a_sw_0(u32(7))]), u32(1));
            atomicStore(&(atom_0[a_sw_sum_0(_S1353) + u32(36) - u32(6)]), i_58);
        }
        side_15 = side_15 + u32(1);
    }
    return;
}

fn sw_chunk_0( j_34 : u32) -> u32
{
    var _S1354 : u32 = atomicLoad(&(atom_0[a_sw_chunk_0(j_34)]));
    return _S1354;
}

fn sw_strikers_0() -> u32
{
    var _S1355 : u32 = atomicLoad(&(atom_0[a_sw_0(u32(0))]));
    return min(_S1355, u32(128));
}

struct SwWay_0
{
     from_9 : vec3<f32>,
     extent_0 : f32,
     v_34 : vec3<f32>,
};

fn sw_way_0( i_59 : u32,  k_115 : ptr<function, u32>) -> SwWay_0
{
    var way_0 : SwWay_0;
    var strikers_0 : u32 = sw_strikers_0();
    if(i_59 < strikers_0)
    {
        var at_46 : u32 = sw_shape_0(i_59);
        var mover_1 : u32 = sw_mover_0((bitcast<u32>((sw_0[at_46 + u32(3)].x))));
        (*k_115) = u32(4294967295);
        way_0.from_9 = sw_0[mover_1].xyz + rotate_0(quat_of_0(sw_0[mover_1 + u32(2)]), sw_0[at_46].xyz);
        way_0.extent_0 = sw_extent_0(at_46);
        way_0.v_34 = sw_0[mover_1 + u32(3)].xyz;
        return way_0;
    }
    var _S1356 : u32 = atomicLoad(&(atom_0[a_sw_sum_0(i_59 - strikers_0) + u32(36) - u32(6)]));
    var _S1357 : u32 = sw_chunk_0(_S1356);
    (*k_115) = _S1357;
    var x_19 : SwBox_0 = sw_box_0(_S1357);
    way_0.from_9 = x_19.c_41;
    way_0.extent_0 = length(x_19.half_5);
    way_0.v_34 = x_19.v_32;
    return way_0;
}

fn sw_way_1( i_60 : u32,  k_116 : ptr<function, u32>) -> SwWay_0
{
    var way_1 : SwWay_0;
    var strikers_1 : u32 = sw_strikers_0();
    if(i_60 < strikers_1)
    {
        var at_47 : u32 = sw_shape_0(i_60);
        var mover_2 : u32 = sw_mover_0((bitcast<u32>((sw_0[at_47 + u32(3)].x))));
        (*k_116) = u32(4294967295);
        way_1.from_9 = sw_0[mover_2].xyz + rotate_0(quat_of_0(sw_0[mover_2 + u32(2)]), sw_0[at_47].xyz);
        way_1.extent_0 = sw_extent_0(at_47);
        way_1.v_34 = sw_0[mover_2 + u32(3)].xyz;
        return way_1;
    }
    var _S1358 : u32 = atomicLoad(&(atom_0[a_sw_sum_0(i_60 - strikers_1) + u32(36) - u32(6)]));
    var _S1359 : u32 = sw_chunk_0(_S1358);
    (*k_116) = _S1359;
    var x_20 : SwBox_0 = sw_box_0(_S1359);
    way_1.from_9 = x_20.c_41;
    way_1.extent_0 = length(x_20.half_5);
    way_1.v_34 = x_20.v_32;
    return way_1;
}

struct SwListed_0
{
     c_42 : vec3<f32>,
     round_0 : f32,
     v_35 : vec3<f32>,
     body_2 : u32,
     way_2 : vec3<f32>,
     on_0 : u32,
     j_35 : u32,
     k_117 : u32,
};

fn sw_listed_of_0( j_36 : u32,  on_1 : u32) -> SwListed_0
{
    var x_21 : SwListed_0;
    x_21.j_35 = j_36;
    var _S1360 : u32 = sw_chunk_0(j_36);
    x_21.k_117 = _S1360;
    x_21.on_0 = on_1;
    var box_1 : SwBox_0 = sw_box_0(_S1360);
    x_21.c_42 = box_1.c_41;
    x_21.round_0 = length(box_1.half_5);
    x_21.v_35 = box_1.v_32;
    x_21.body_2 = body_of_0(_S1360);
    var none_0 : u32;
    var _S1361 : SwWay_0 = sw_way_0(on_1, &(none_0));
    x_21.way_2 = _S1361.v_34;
    return x_21;
}

fn sw_listed_keep_0( n_17 : u32,  x_22 : SwListed_0)
{
    var at_48 : u32 = sw_beyond_0(n_17);
    sw_0[at_48] = vec4<f32>(x_22.c_42, x_22.round_0);
    sw_0[at_48 + u32(1)] = vec4<f32>(x_22.v_35, (bitcast<f32>((x_22.body_2))));
    sw_0[at_48 + u32(2)] = vec4<f32>(x_22.way_2, (bitcast<f32>((x_22.on_0))));
    sw_0[at_48 + u32(3)] = (bitcast<vec4<f32>>((vec4<u32>(x_22.j_35, x_22.k_117, u32(0), u32(0)))));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_near(@builtin(global_invocation_id) id_121 : vec3<u32>)
{
    var j_37 : u32 = id_121.x;
    var _S1362 : u32 = a_counters_0();
    var _S1363 : u32 = atomicLoad(&(atom_0[_S1362 + u32(19)]));
    var _S1364 : bool;
    if(j_37 >= _S1363)
    {
        _S1364 = true;
    }
    else
    {
        _S1364 = j_37 >= (params_0.sw_pieces_0);
    }
    if(_S1364)
    {
        _S1364 = true;
    }
    else
    {
        var _S1365 : u32 = atomicLoad(&(atom_0[_S1362 + u32(18)]));
        _S1364 = _S1365 < u32(2);
    }
    if(_S1364)
    {
        return;
    }
    var own_1 : u32 = sw_chunk_0(j_37);
    var _S1366 : SwBox_0 = sw_box_0(own_1);
    var _S1367 : u32 = sw_strikers_0();
    var _S1368 : u32 = atomicLoad(&(atom_0[a_sw_0(u32(7))]));
    var _S1369 : u32 = _S1367 + _S1368;
    var first_7 : u32 = u32(4294967295);
    var best_5 : u32 = u32(4294967295);
    var i_61 : u32 = u32(0);
    loop
    {
        if(i_61 < _S1369)
        {
        }
        else
        {
            break;
        }
        var k_118 : u32;
        var way_3 : SwWay_0 = sw_way_1(i_61, &(k_118));
        var path_3 : vec3<f32> = (way_3.v_34 - _S1366.v_32) * vec3<f32>(sw_0[i32(0)].z);
        var to_4 : vec3<f32> = _S1366.c_41 - way_3.from_9;
        var along_4 : f32 = clamp(dot(to_4, path_3) / max(dot(path_3, path_3), 9.99999968265522539e-21f), 0.0f, 1.0f);
        if(!((length(to_4 - path_3 * vec3<f32>(along_4))) <= (way_3.extent_0 + length(_S1366.half_5) + along_4 * length(path_3))))
        {
            if(k_118 == u32(4294967295))
            {
                _S1364 = true;
            }
            else
            {
                _S1364 = (body_of_0(k_118)) != (body_of_0(own_1));
            }
        }
        else
        {
            _S1364 = false;
        }
        if(_S1364)
        {
            i_61 = i_61 + u32(1);
            continue;
        }
        if(k_118 == u32(4294967295))
        {
            best_5 = i_61;
            break;
        }
        var first_8 : u32;
        var best_6 : u32;
        if(k_118 < first_7)
        {
            first_8 = k_118;
            best_6 = i_61;
        }
        else
        {
            first_8 = first_7;
            best_6 = best_5;
        }
        first_7 = first_8;
        best_5 = best_6;
        i_61 = i_61 + u32(1);
    }
    if(best_5 == u32(4294967295))
    {
        return;
    }
    var _S1370 : u32 = atomicAdd(&(atom_0[a_sw_0(u32(6))]), u32(1));
    var _S1371 : SwListed_0 = sw_listed_of_0(j_37, best_5);
    sw_listed_keep_0(_S1370, _S1371);
    atomicStore(&(atom_0[a_sw_sum_0(j_37) + u32(36) - u32(3)]), best_5 + u32(1));
    return;
}

var<workgroup> g_sw_met_0 : atomic<u32>;

fn sw_listed_0( n_18 : u32) -> SwListed_0
{
    var at_49 : u32 = sw_beyond_0(n_18);
    var _S1372 : vec4<f32> = load_fixed_0(at_49);
    var _S1373 : vec4<f32> = load_fixed_0(at_49 + u32(1));
    var _S1374 : vec4<f32> = load_fixed_0(at_49 + u32(2));
    var x3_0 : vec4<u32> = (bitcast<vec4<u32>>((load_fixed_0(at_49 + u32(3)))));
    var x_23 : SwListed_0;
    x_23.c_42 = _S1372.xyz;
    x_23.round_0 = _S1372.w;
    x_23.v_35 = _S1373.xyz;
    x_23.body_2 = (bitcast<u32>((_S1373.w)));
    x_23.way_2 = _S1374.xyz;
    x_23.on_0 = (bitcast<u32>((_S1374.w)));
    x_23.j_35 = x3_0.x;
    x_23.k_117 = x3_0.y;
    return x_23;
}

fn sw_ahead_at_0( a_25 : SwListed_0,  b_113 : SwListed_0,  v_36 : vec3<f32>) -> bool
{
    var _S1375 : vec3<f32> = b_113.c_42 - a_25.c_42;
    var a_behind_0 : bool = (dot(_S1375, v_36 - vec3<f32>(0.5f) * (a_25.v_35 + b_113.v_35))) > 0.0f;
    var r_46 : vec3<f32>;
    if(a_behind_0)
    {
        r_46 = b_113.v_35;
    }
    else
    {
        r_46 = a_25.v_35;
    }
    var d_43 : vec3<f32> = v_36 - r_46;
    var speed_19 : f32 = length(d_43);
    if(speed_19 <= 0.0f)
    {
        return false;
    }
    var d_44 : vec3<f32> = d_43 / vec3<f32>(speed_19);
    if(a_behind_0)
    {
        r_46 = _S1375;
    }
    else
    {
        r_46 = a_25.c_42 - b_113.c_42;
    }
    var ahead_0 : f32 = dot(r_46, d_44);
    var reach_0 : f32 = a_25.round_0 + b_113.round_0;
    var _S1376 : f32 = ahead_0 - reach_0;
    var _S1377 : bool;
    if(_S1376 <= (2.0f * speed_19 * (sw_0[i32(0)].z - sw_0[i32(0)].y)))
    {
        _S1377 = (length(r_46 - d_44 * vec3<f32>(ahead_0))) <= (reach_0 + max(_S1376, 0.0f));
    }
    else
    {
        _S1377 = false;
    }
    return _S1377;
}

fn sw_ahead_0( x_24 : SwListed_0,  y_5 : SwListed_0) -> bool
{
    if((x_24.body_2) == (y_5.body_2))
    {
        return false;
    }
    var a_26 : SwListed_0;
    var b_114 : SwListed_0;
    if((y_5.k_117) < (x_24.k_117))
    {
        a_26 = y_5;
        b_114 = x_24;
    }
    else
    {
        a_26 = x_24;
        b_114 = y_5;
    }
    var _S1378 : bool;
    if(sw_ahead_at_0(a_26, b_114, x_24.way_2))
    {
        _S1378 = true;
    }
    else
    {
        if((x_24.on_0) != (y_5.on_0))
        {
            _S1378 = sw_ahead_at_0(a_26, b_114, y_5.way_2);
        }
        else
        {
            _S1378 = false;
        }
    }
    return _S1378;
}

fn sw_beside_first_0( k_119 : u32) -> u32
{
    return (bitcast<u32>((ext_0[params_0.ext_chunks_0 + u32(4) * k_119 + u32(3)].w)));
}

fn sw_beside_0( at_50 : u32) -> u32
{
    return (bitcast<u32>((ext_0[params_0.ext_near_0 + at_50 / u32(4)][at_50 % u32(4)])));
}

fn sw_joined_0( k_120 : u32,  i_62 : u32) -> bool
{
    var _S1379 : bool;
    if(work_0[w_alive_0() + i_62] != u32(0))
    {
        _S1379 = true;
    }
    else
    {
        var _S1380 : u32;
        if((bonds_0[i_62].x) == k_120)
        {
            _S1380 = bonds_0[i_62].y;
        }
        else
        {
            _S1380 = bonds_0[i_62].x;
        }
        _S1379 = (body_of_0(_S1380)) == (body_of_0(k_120));
    }
    return _S1379;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_count(@builtin(workgroup_id) group_5 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var j_38 : u32 = group_5.x;
    var k_121 : u32 = sw_chunk_0(j_38);
    var _S1381 : u32 = a_sw_sum_0(j_38) + u32(36);
    var _S1382 : u32 = _S1381 - u32(2);
    var rows_0 : u32 = atomicLoad(&(atom_0[_S1382]));
    var on_2 : u32 = atomicLoad(&(atom_0[_S1381 - u32(3)]));
    var _S1383 : bool = lane_0 == u32(0);
    if(_S1383)
    {
        atomicStore(&(g_sw_met_0), rows_0);
    }
    workgroupBarrier();
    var next_4 : u32;
    var met_0 : u32;
    var e_19 : u32;
    if(on_2 != u32(0))
    {
        var _S1384 : SwListed_0 = sw_listed_of_0(j_38, on_2 - u32(1));
        var _S1385 : u32 = atomicLoad(&(atom_0[a_sw_0(u32(6))]));
        next_4 = lane_0;
        met_0 = u32(0);
        loop
        {
            if(next_4 < _S1385)
            {
            }
            else
            {
                break;
            }
            if(sw_ahead_0(_S1384, sw_listed_0(next_4)))
            {
                e_19 = u32(1);
            }
            else
            {
                e_19 = u32(0);
            }
            var met_1 : u32 = met_0 + e_19;
            next_4 = next_4 + u32(64);
            met_0 = met_1;
        }
    }
    else
    {
        met_0 = u32(0);
    }
    var intact_4 : u32;
    if(_S1383)
    {
        next_4 = sw_beside_first_0(k_121);
        loop
        {
            if(next_4 != u32(0))
            {
            }
            else
            {
                break;
            }
            var l_9 : u32 = sw_beside_0(next_4 - u32(1));
            if((body_of_0((l_9 & (u32(2147483647))))) == (body_of_0(k_121)))
            {
                e_19 = u32(1);
            }
            else
            {
                e_19 = u32(0);
            }
            var met_2 : u32 = met_0 + e_19;
            if(((l_9 >> (u32(31)))) != u32(0))
            {
                next_4 = u32(0);
            }
            else
            {
                next_4 = next_4 + u32(1);
            }
            met_0 = met_2;
        }
        var row_8 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * k_121];
        var _S1386 : u32 = (bitcast<u32>((row_8.x)));
        e_19 = u32(0);
        intact_4 = u32(0);
        loop
        {
            if(e_19 < (bitcast<u32>((row_8.y))))
            {
            }
            else
            {
                break;
            }
            if(sw_joined_0(k_121, adj_bond_0(_S1386 + e_19)))
            {
                next_4 = u32(1);
            }
            else
            {
                next_4 = u32(0);
            }
            var intact_5 : u32 = intact_4 + next_4;
            e_19 = e_19 + u32(1);
            intact_4 = intact_5;
        }
    }
    else
    {
        intact_4 = u32(0);
    }
    if(met_0 != u32(0))
    {
        var _S1387 : u32 = atomicAdd(&(g_sw_met_0), met_0);
    }
    workgroupBarrier();
    if(lane_0 != u32(0))
    {
        return;
    }
    var _S1388 : u32 = atomicLoad(&(g_sw_met_0));
    atomicStore(&(atom_0[_S1382]), _S1388);
    atomicStore(&(atom_0[_S1381 - u32(1)]), (intact_4 | (((rows_0 << (u32(16)))))));
    return;
}

fn sw_parity_0( s_66 : u32) -> u32
{
    return (((s_66 & (u32(2)))) << (u32(30)));
}

fn sw_rounded_0( x_25 : f32) -> u32
{
    return u32(clamp(i32(((bitcast<u32>((x_25))) >> (u32(20)))) - i32(863), i32(0), i32(255)));
}

fn sw_give_0( at_51 : u32,  mark_7 : u32,  m_18 : SwMotion_0,  stray_0 : vec2<f32>)
{
    var _S1389 : array<u32, i32(14)> = array<u32, i32(14)>( (bitcast<u32>((m_18.u_21.x))), (bitcast<u32>((m_18.u_21.y))), (bitcast<u32>((m_18.u_21.z))), (bitcast<u32>((m_18.far_0))), (bitcast<u32>((m_18.q_53.x_0))), (bitcast<u32>((m_18.q_53.y_0))), (bitcast<u32>((m_18.q_53.z_0))), (bitcast<u32>((m_18.q_53.w_0))), (bitcast<u32>((m_18.v_29.x))), (bitcast<u32>((m_18.v_29.y))), (bitcast<u32>((m_18.v_29.z))), (bitcast<u32>((m_18.w_25.x))), (bitcast<u32>((m_18.w_25.y))), (bitcast<u32>((m_18.w_25.z))) );
    var _S1390 : u32 = ((((sw_rounded_0(stray_0.x)) | ((((sw_rounded_0(stray_0.y)) << (u32(8))))))) << (u32(14)));
    var i_63 : u32 = u32(0);
    var tops_0 : u32 = _S1390;
    loop
    {
        if(i_63 < u32(14))
        {
        }
        else
        {
            break;
        }
        var _S1391 : u32 = i_63;
        var _S1392 : u32 = atomicExchange(&(atom_0[at_51 + i_63]), ((((_S1389[i_63]) & (u32(2147483647)))) | (mark_7)));
        var tops_1 : u32 = (tops_0 | ((((((_S1389[_S1391]) >> (u32(31)))) << (i_63)))));
        i_63 = i_63 + u32(1);
        tops_0 = tops_1;
    }
    var _S1393 : u32 = atomicExchange(&(atom_0[at_51 + u32(14)]), (tops_0 | (mark_7)));
    return;
}

fn sw_give_first_0( j_39 : u32,  m_19 : SwMotion_0)
{
    sw_give_0(a_sw_out_0(j_39, u32(0)), sw_parity_0(u32(0)), m_19, vec2<f32>(0.0f));
    var i_64 : u32 = u32(0);
    loop
    {
        if(i_64 <= u32(14))
        {
        }
        else
        {
            break;
        }
        atomicStore(&(atom_0[a_sw_out_0(j_39, u32(1)) + i_64]), u32(2147483648));
        i_64 = i_64 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_pack(@builtin(global_invocation_id) id_122 : vec3<u32>)
{
    var j_40 : u32 = id_122.x;
    var _S1394 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(19)]));
    var _S1395 : bool;
    if(j_40 >= _S1394)
    {
        _S1395 = true;
    }
    else
    {
        _S1395 = j_40 >= (params_0.sw_pieces_0);
    }
    if(_S1395)
    {
        return;
    }
    var k_122 : u32 = sw_chunk_0(j_40);
    var s_67 : u32 = body_of_0(k_122);
    var b_115 : u32 = u32(7) * s_67;
    var q_56 : Quat_0;
    var origin_27 : vec3<f32>;
    structure_pose_6(s_67, b_115, &(q_56), &(origin_27));
    var _S1396 : u32 = u32(4) * k_122;
    var c0_10 : vec4<f32> = chunks_0[_S1396];
    var c1_7 : vec4<f32> = chunks_0[_S1396 + u32(1)];
    var c2_8 : vec4<f32> = chunks_0[_S1396 + u32(2)];
    var _S1397 : f32 = max(ext_0[params_0.ext_chunks_0 + _S1396].z, 1.0f);
    var fixed_3 : bool = ((info_0[k_122] & (u32(1)))) != u32(0);
    var held_2 : bool = (bodies_0[b_115].w) == 0.0f;
    var _S1398 : u32 = u32(3) * k_122;
    var box_2 : Quat_0 = quat_of_0(geometry_0[_S1398 + u32(2)]);
    var e0_0 : vec3<f32> = rotate_0(box_2, vec3<f32>(1.0f, 0.0f, 0.0f));
    var e1_1 : vec3<f32> = rotate_0(box_2, vec3<f32>(0.0f, 1.0f, 0.0f));
    var e2_1 : vec3<f32> = rotate_0(box_2, vec3<f32>(0.0f, 0.0f, 1.0f));
    var _S1399 : f32 = c1_7.w;
    var _S1400 : f32 = c2_8.x;
    var i0_0 : vec3<f32> = vec3<f32>(c1_7.x, _S1399, _S1400);
    var _S1401 : f32 = c2_8.y;
    var i1_0 : vec3<f32> = vec3<f32>(_S1399, c1_7.y, _S1401);
    var i2_3 : vec3<f32> = vec3<f32>(_S1400, _S1401, c1_7.z);
    var inertia_3 : vec3<f32> = vec3<f32>(dot(e0_0, vec3<f32>(dot(i0_0, e0_0), dot(i1_0, e0_0), dot(i2_3, e0_0))), dot(e1_1, vec3<f32>(dot(i0_0, e1_1), dot(i1_0, e1_1), dot(i2_3, e1_1))), dot(e2_1, vec3<f32>(dot(i0_0, e2_1), dot(i1_0, e2_1), dot(i2_3, e2_1))));
    var _S1402 : vec3<f32> = c0_10.xyz;
    var rest_0 : vec3<f32> = origin_27 + rotate_0(q_56, _S1402);
    var _S1403 : u32 = a_sw_sum_0(j_40) + u32(36);
    var _S1404 : u32 = _S1403 - u32(1);
    var counted_1 : u32 = atomicLoad(&(atom_0[_S1404]));
    var intact_6 : u32 = (counted_1 & (u32(65535)));
    var rows_1 : u32 = (counted_1 >> (u32(16)));
    var touches_0 : u32 = atomicLoad(&(atom_0[_S1403 - u32(2)]));
    var _S1405 : u32 = intact_6 + touches_0;
    var base_10 : u32 = atomicAdd(&(atom_0[a_sw_0(u32(3))]), _S1405);
    atomicStore(&(atom_0[_S1404]), base_10 + intact_6);
    var at_52 : u32 = sw_piece_0(j_40);
    var _S1406 : f32;
    if(fixed_3)
    {
        _S1406 = 0.0f;
    }
    else
    {
        _S1406 = 1.0f / (c0_10.w * _S1397);
    }
    sw_0[at_52] = vec4<f32>(rest_0, _S1406);
    sw_0[at_52 + u32(1)] = geometry_0[_S1398 + u32(1)];
    var v_b_0 : vec3<f32>;
    if(fixed_3)
    {
        v_b_0 = vec3<f32>(0.0f);
    }
    else
    {
        v_b_0 = vec3<f32>(1.0f) / (inertia_3 * vec3<f32>(_S1397));
    }
    sw_0[at_52 + u32(2)] = vec4<f32>(v_b_0, (bitcast<f32>((base_10))));
    sw_0[at_52 + u32(3)] = quat_vec_0(normalized_0(quat_mul_0(q_56, box_2)));
    sw_0[at_52 + u32(4)] = vec4<f32>(rotate_0(q_56, geometry_0[_S1398].xyz - _S1402), (bitcast<f32>(((_S1405 | (((rows_1 << (u32(16))))))))));
    var slot_34 : u32 = atomicLoad(&(atom_0[a_sw_slot_0(s_67)]));
    if(held_2)
    {
        _S1406 = 1.0f;
    }
    else
    {
        _S1406 = 0.0f;
    }
    var _S1407 : u32;
    if(((slot_34 & (u32(1073741824)))) != u32(0))
    {
        _S1407 = u32(4096);
    }
    else
    {
        _S1407 = slot_34 - u32(1);
    }
    sw_0[at_52 + u32(5)] = vec4<f32>(_S1406, (bitcast<f32>((_S1407))), (bitcast<f32>((s_67))), (bitcast<f32>((k_122))));
    var t0_5 : f32 = sw_0[i32(0)].y;
    if(held_2)
    {
        v_b_0 = vec3<f32>(0.0f);
    }
    else
    {
        v_b_0 = from_rubble_0(bodies_0[b_115 + u32(3)].xyz);
    }
    var w_b_0 : vec3<f32>;
    if(held_2)
    {
        w_b_0 = vec3<f32>(0.0f);
    }
    else
    {
        w_b_0 = from_rubble_0(bodies_0[b_115 + u32(4)].xyz);
    }
    var m_20 : SwMotion_0;
    m_20.v_29 = v_b_0 + cross(w_b_0, rest_0 - from_rubble_0(bodies_0[b_115].xyz));
    m_20.w_25 = w_b_0;
    var u_s_0 : vec3<f32>;
    if(held_2)
    {
        u_s_0 = rotate_0(q_56, lp_0[st_x_0(k_122, u32(0), lp_settled_0(k_122))].xyz);
    }
    else
    {
        u_s_0 = vec3<f32>(0.0f);
    }
    var r_s_0 : vec3<f32>;
    if(held_2)
    {
        r_s_0 = rotate_0(q_56, lp_0[st_x_0(k_122, u32(0), lp_settled_0(k_122)) + u32(1)].xyz);
    }
    else
    {
        r_s_0 = vec3<f32>(0.0f);
    }
    var _S1408 : vec3<f32> = vec3<f32>(t0_5);
    var _S1409 : vec3<f32> = u_s_0 + m_20.v_29 * _S1408;
    m_20.u_21 = _S1409;
    var _S1410 : Quat_0 = sw_small_turn_0(r_s_0 + w_b_0 * _S1408);
    m_20.q_53 = _S1410;
    m_20.t_26 = t0_5;
    m_20.far_0 = 0.0f;
    sw_store_0(at_52 + u32(6), m_20);
    sw_store_0(at_52 + u32(10), m_20);
    sw_give_first_0(j_40, m_20);
    sw_0[at_52 + u32(14)] = vec4<f32>(_S1409, 0.0f);
    sw_0[at_52 + u32(15)] = quat_vec_0(_S1410);
    return;
}

fn sw_sides_1( at_53 : u32) -> u32
{
    return ((bitcast<u32>((sw_0[at_53 + u32(4)].w))) & (u32(65535)));
}

fn sw_held_0( j_41 : u32) -> u32
{
    var _S1411 : u32;
    if((sw_0[sw_piece_0(j_41)].w) == 0.0f)
    {
        _S1411 = u32(268435456);
    }
    else
    {
        _S1411 = u32(0);
    }
    return _S1411;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_tie(@builtin(global_invocation_id) id_123 : vec3<u32>)
{
    var j_42 : u32 = id_123.x;
    var _S1412 : u32 = atomicLoad(&(atom_0[a_counters_0() + u32(19)]));
    var _S1413 : bool;
    if(j_42 >= _S1412)
    {
        _S1413 = true;
    }
    else
    {
        _S1413 = j_42 >= (params_0.sw_pieces_0);
    }
    if(_S1413)
    {
        return;
    }
    var k_123 : u32 = sw_chunk_0(j_42);
    var q_57 : Quat_0;
    var origin_28 : vec3<f32>;
    structure_pose_6(body_of_0(k_123), u32(7) * body_of_0(k_123), &(q_57), &(origin_28));
    var row_9 : vec4<f32> = ext_0[params_0.ext_chunks_0 + u32(4) * k_123];
    var _S1414 : u32 = (bitcast<u32>((row_9.x)));
    var _S1415 : u32 = (bitcast<u32>((row_9.y)));
    var _S1416 : u32 = sw_piece_0(j_42);
    var base_11 : u32 = (bitcast<u32>((sw_0[_S1416 + u32(2)].w)));
    if((base_11 + sw_sides_1(_S1416)) > (params_0.sw_sides_0))
    {
        return;
    }
    var _S1417 : u32 = sw_side_0(base_11);
    var f_26 : u32 = u32(0);
    var o_17 : u32 = _S1417;
    loop
    {
        if(f_26 < _S1415)
        {
        }
        else
        {
            break;
        }
        var i_65 : u32 = adj_bond_0(_S1414 + f_26);
        if(!sw_joined_0(k_123, i_65))
        {
            f_26 = f_26 + u32(1);
            continue;
        }
        var bond_20 : LpBond_0 = lp_bond_0(i_65);
        var mat_6 : JointMaterial_0 = lp_material_0(bond_20.law_0.ids_3.x);
        var ends_0 : vec4<u32> = bonds_0[i_65];
        var _S1418 : u32 = ends_0.x;
        var is_a_0 : bool = _S1418 == k_123;
        var _S1419 : u32 = w_carry_0();
        var _S1420 : u32;
        if(is_a_0)
        {
            _S1420 = ends_0.y;
        }
        else
        {
            _S1420 = _S1418;
        }
        var other_2 : u32 = work_0[_S1419 + _S1420] - u32(1);
        var _S1421 : u32 = u32(4) * _S1418;
        var ma_0 : f32 = chunks_0[_S1421].w;
        var _S1422 : u32 = u32(4) * ends_0.y;
        var mb_1 : f32 = chunks_0[_S1422].w;
        var _S1423 : u32 = u32(10) * i_65;
        var weibull_0 : f32 = ext_0[_S1423 + u32(1)].w;
        var buckling_0 : f32 = ext_0[_S1423 + u32(2)].w;
        var _S1424 : vec3<f32> = rotate_0(q_57, bond_20.centroid_0 - chunks_0[_S1421].xyz);
        var _S1425 : u32 = (other_2 | ((sw_held_0(other_2))));
        var _S1426 : u32;
        if(is_a_0)
        {
            _S1426 = u32(2147483648);
        }
        else
        {
            _S1426 = u32(0);
        }
        var _S1427 : u32 = (_S1425 | (_S1426));
        var _S1428 : u32;
        if((mat_6.kind_flags_0.x) == u32(1))
        {
            _S1428 = u32(1073741824);
        }
        else
        {
            _S1428 = u32(0);
        }
        sw_0[o_17] = vec4<f32>(_S1424, (bitcast<f32>(((_S1427 | (_S1428))))));
        sw_0[o_17 + u32(1)] = vec4<f32>(rotate_0(q_57, bond_20.centroid_0 - chunks_0[_S1422].xyz), ext_0[_S1423].w);
        sw_0[o_17 + u32(2)] = vec4<f32>(rotate_0(q_57, bond_20.t1_2), ma_0 * mb_1 / (ma_0 + mb_1));
        sw_0[o_17 + u32(3)] = vec4<f32>(rotate_0(q_57, bond_20.n_6), (bitcast<f32>((i_65))));
        sw_0[o_17 + u32(4)] = vec4<f32>(bond_20.law_0.stiff0_0.y, bond_20.law_0.stiff0_0.x, bond_20.law_0.stiff0_0.z, bond_20.law_0.stiff0_0.w);
        sw_0[o_17 + u32(5)] = vec4<f32>(bond_20.law_0.stiff1_0.x, bond_20.law_0.geom0_0.x, bond_20.law_0.geom0_0.w, mat_6.strength_0.w);
        sw_0[o_17 + u32(6)] = vec4<f32>(bond_20.law_0.geom0_0.y, bond_20.law_0.geom0_0.z, bond_20.law_0.geom1_0.x, bond_20.law_0.geom1_0.y);
        sw_0[o_17 + u32(7)] = min(vec4<f32>(mat_6.strength_0.x, mat_6.strength_0.y, mat_6.strength_0.z, mat_6.energy_0.x) * vec4<f32>(weibull_0), vec4<f32>(1.00000001504746622e+30f));
        var _S1429 : f32 = mat_6.energy_0.y;
        var _S1430 : f32 = mat_6.energy_0.z;
        var _S1431 : f32 = mat_6.energy_0.w;
        var _S1432 : f32;
        if(buckling_0 > 0.0f)
        {
            _S1432 = buckling_0;
        }
        else
        {
            _S1432 = 1.00000001504746622e+30f;
        }
        sw_0[o_17 + u32(8)] = vec4<f32>(_S1429, _S1430, _S1431, _S1432);
        var broken_2 : bool = work_0[w_alive_0() + i_65] == u32(0);
        var _S1433 : f32;
        if(broken_2)
        {
            _S1433 = 1.0f;
        }
        else
        {
            _S1433 = 0.0f;
        }
        sw_0[o_17 + u32(9)] = vec4<f32>(_S1433, 0.0f, 0.0f, 0.0f);
        var _S1434 : f32;
        if(broken_2)
        {
            _S1434 = 1.00000001504746622e+30f;
        }
        else
        {
            _S1434 = 0.0f;
        }
        sw_0[o_17 + u32(10)] = vec4<f32>(0.0f, 0.0f, 0.0f, _S1434);
        o_17 = o_17 + u32(13);
        f_26 = f_26 + u32(1);
    }
    return;
}

fn sw_nearest_0( at_54 : u32,  p_35 : vec3<f32>) -> vec3<f32>
{
    var box_3 : Quat_0 = quat_of_0(sw_0[at_54 + u32(3)]);
    var centre_6 : vec3<f32> = sw_0[at_54].xyz + sw_0[at_54 + u32(4)].xyz;
    var half_6 : vec3<f32> = sw_0[at_54 + u32(1)].xyz;
    return centre_6 + rotate_0(box_3, clamp(rotate_0(conj_0(box_3), p_35 - centre_6), (vec3<f32>(0) - half_6), half_6));
}

fn sw_across_0( at_55 : u32,  n_19 : vec3<f32>) -> vec2<f32>
{
    var half_7 : vec3<f32> = sw_0[at_55 + u32(1)].xyz;
    var l_10 : vec3<f32> = abs(rotate_0(conj_0(quat_of_0(sw_0[at_55 + u32(3)])), n_19));
    return vec2<f32>(dot(l_10, half_7), 4.0f * dot(l_10, half_7.yzx * half_7.zxy));
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_touch(@builtin(global_invocation_id) id_124 : vec3<u32>)
{
    var row_10 : u32;
    var k_124 : vec2<u32>;
    var _S1435 : bool = sw_between_0(id_124.x, &(row_10), &(k_124));
    if(!_S1435)
    {
        return;
    }
    var _S1436 : u32 = w_carry_0();
    var _S1437 : u32 = work_0[_S1436 + k_124.x];
    var _S1438 : u32 = work_0[_S1436 + k_124.y];
    var j_43 : vec2<u32> = vec2<u32>(work_0[_S1436 + k_124.x], work_0[_S1436 + k_124.y]);
    var _S1439 : bool;
    if(work_0[_S1436 + k_124.x] == u32(0))
    {
        _S1439 = true;
    }
    else
    {
        _S1439 = _S1438 == u32(0);
    }
    if(_S1439)
    {
        _S1439 = true;
    }
    else
    {
        _S1439 = (max(_S1437, _S1438)) > (params_0.sw_pieces_0);
    }
    if(_S1439)
    {
        return;
    }
    var ids_6 : vec4<u32> = (bitcast<vec4<u32>>((engine_contacts_0[row_10])));
    var _S1440 : u32 = sw_piece_0(_S1437 - u32(1));
    var _S1441 : u32 = sw_piece_0(_S1438 - u32(1));
    var a_27 : u32 = u32(7) * (bitcast<u32>((colliders_0[u32(4) * ids_6.x].x)));
    var b_116 : u32 = u32(7) * (bitcast<u32>((colliders_0[u32(4) * ids_6.y].x)));
    var pa_5 : vec3<f32> = from_rubble_0(bodies_0[a_27].xyz + rotate_0(quat_of_0(bodies_0[a_27 + u32(1)]), engine_contacts_0[row_10 + u32(2)].xyz));
    var pb_6 : vec3<f32> = from_rubble_0(bodies_0[b_116].xyz + rotate_0(quat_of_0(bodies_0[b_116 + u32(1)]), engine_contacts_0[row_10 + u32(3)].xyz));
    var n_20 : vec3<f32> = from_rubble_0(engine_contacts_0[row_10 + u32(1)].xyz);
    var _S1442 : vec3<f32> = pb_6 - pa_5;
    var _S1443 : vec3<f32> = n_20 * vec3<f32>(dot(_S1442, n_20));
    var pa_6 : vec3<f32>;
    var pb_7 : vec3<f32>;
    var side_16 : u32;
    if((length(_S1442 - _S1443)) > 0.00999999977648258f)
    {
        pa_6 = pb_6;
        side_16 = u32(0);
        loop
        {
            if(side_16 < u32(4))
            {
            }
            else
            {
                break;
            }
            var _S1444 : vec3<f32> = sw_nearest_0(_S1441, sw_nearest_0(_S1440, pa_6));
            var _S1445 : u32 = side_16 + u32(1);
            pa_6 = _S1444;
            side_16 = _S1445;
        }
        var _S1446 : vec3<f32> = pa_6;
        pa_6 = pa_6 - _S1443;
        pb_7 = _S1446;
    }
    else
    {
        pa_6 = pa_5;
        pb_7 = pb_6;
    }
    var sa_2 : vec2<f32> = sw_across_0(_S1440, n_20);
    var sb_8 : vec2<f32> = sw_across_0(_S1441, n_20);
    var _S1447 : f32 = min(sa_2.y, sb_8.y);
    var _S1448 : f32 = 0.25f * _S1447 / (sa_2.x / sw_0[_S1440 + u32(1)].w + sb_8.x / sw_0[_S1441 + u32(1)].w);
    side_16 = u32(0);
    loop
    {
        if(side_16 < u32(2))
        {
        }
        else
        {
            break;
        }
        var e_20 : u32 = atomicAdd(&(atom_0[a_sw_sum_0(j_43[side_16] - u32(1)) + u32(36) - u32(1)]), u32(1));
        if(e_20 >= (params_0.sw_sides_0))
        {
            side_16 = side_16 + u32(1);
            continue;
        }
        var o_18 : u32 = sw_side_0(e_20);
        var _S1449 : vec3<f32> = pa_6 - sw_0[_S1440].xyz;
        var _S1450 : u32 = u32(1) - side_16;
        var _S1451 : u32 = j_43[_S1450] - u32(1);
        var _S1452 : u32 = (((_S1451 | ((sw_held_0(_S1451))))) | (u32(536870912)));
        var _S1453 : u32;
        if(side_16 == u32(0))
        {
            _S1453 = u32(2147483648);
        }
        else
        {
            _S1453 = u32(0);
        }
        sw_0[o_18] = vec4<f32>(_S1449, (bitcast<f32>(((_S1452 | (_S1453))))));
        sw_0[o_18 + u32(1)] = vec4<f32>(pb_7 - sw_0[_S1441].xyz, _S1448);
        sw_0[o_18 + u32(2)] = vec4<f32>(pb_7 - pa_6, max(engine_contacts_0[row_10 + u32(3)].w, 0.0f));
        sw_0[o_18 + u32(3)] = vec4<f32>(n_20, (bitcast<f32>((k_124[_S1450]))));
        sw_0[o_18 + u32(4)] = vec4<f32>(sqrt(_S1447), (bitcast<f32>((ids_6.z))), 0.0f, 0.0f);
        var w_27 : u32 = u32(5);
        loop
        {
            if(w_27 < u32(13))
            {
            }
            else
            {
                break;
            }
            sw_0[o_18 + w_27] = vec4<f32>(0.0f);
            w_27 = w_27 + u32(1);
        }
        sw_0[o_18 + u32(9)][i32(0)] = 1.00000001504746622e+30f;
        side_16 = side_16 + u32(1);
    }
    return;
}

var<workgroup> g_sw_key_0 : array<vec2<u32>, i32(1024)>;

fn sw_has_rows_0( l_11 : u32,  base_12 : u32,  kept_2 : u32,  rows_2 : u32) -> bool
{
    var has_0 : bool = false;
    var x_26 : u32 = u32(0);
    loop
    {
        if(x_26 < kept_2)
        {
        }
        else
        {
            break;
        }
        if(has_0)
        {
            has_0 = true;
        }
        else
        {
            has_0 = (g_sw_key_0[x_26].x) == l_11;
        }
        x_26 = x_26 + u32(1);
    }
    x_26 = base_12 + kept_2;
    loop
    {
        if(x_26 < rows_2)
        {
        }
        else
        {
            break;
        }
        if(has_0)
        {
            has_0 = true;
        }
        else
        {
            var _S1454 : u32 = sw_side_0(x_26);
            var _S1455 : bool;
            if((((bitcast<u32>((sw_0[_S1454].w))) & (u32(536870912)))) != u32(0))
            {
                _S1455 = (bitcast<u32>((sw_0[_S1454 + u32(3)].w))) == l_11;
            }
            else
            {
                _S1455 = false;
            }
            has_0 = _S1455;
        }
        x_26 = x_26 + u32(1);
    }
    return has_0;
}

fn sw_write_near_0( o_19 : u32,  k_125 : u32,  l_12 : u32,  other_3 : u32,  off_2 : bool)
{
    var _S1456 : f32 = min(ext_0[params_0.ext_chunks_0 + u32(4) * k_125].w, ext_0[params_0.ext_chunks_0 + u32(4) * l_12].w);
    var _S1457 : f32;
    if(off_2)
    {
        _S1457 = 1.0f;
    }
    else
    {
        _S1457 = 0.0f;
    }
    var _S1458 : u32 = (((other_3 | ((sw_held_0(other_3))))) | (u32(1610612736)));
    var i_66 : u32;
    if(k_125 < l_12)
    {
        i_66 = u32(2147483648);
    }
    else
    {
        i_66 = u32(0);
    }
    sw_0[o_19] = vec4<f32>(_S1456, _S1457, 0.0f, (bitcast<f32>(((_S1458 | (i_66))))));
    sw_0[o_19 + u32(3)] = vec4<f32>(0.0f, 0.0f, 0.0f, (bitcast<f32>((l_12))));
    sw_0[o_19 + u32(4)] = vec4<f32>(-1.0f);
    var _S1459 : vec4<f32> = vec4<f32>(0.0f);
    sw_0[o_19 + u32(1)] = _S1459;
    i_66 = u32(8);
    loop
    {
        if(i_66 < u32(11))
        {
        }
        else
        {
            break;
        }
        sw_0[o_19 + i_66] = _S1459;
        i_66 = i_66 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_meets(@builtin(workgroup_id) group_6 : vec3<u32>, @builtin(local_invocation_index) lane_1 : u32)
{
    var i_67 : u32;
    var j_44 : u32 = group_6.x;
    var _S1460 : u32 = a_sw_sum_0(j_44) + u32(36);
    var on_3 : u32 = atomicLoad(&(atom_0[_S1460 - u32(3)]));
    var k_126 : u32 = sw_chunk_0(j_44);
    var me_0 : u32 = sw_piece_0(j_44);
    var base_13 : u32 = (bitcast<u32>((sw_0[me_0 + u32(2)].w)));
    var end_3 : u32 = base_13 + sw_sides_1(me_0);
    var rows_3 : u32 = atomicLoad(&(atom_0[_S1460 - u32(1)]));
    var fits_0 : bool = end_3 <= (params_0.sw_sides_0);
    var next_5 : u32;
    if(fits_0)
    {
        next_5 = min(rows_3 - base_13, u32(1024));
    }
    else
    {
        next_5 = u32(0);
    }
    var x_27 : u32 = lane_1;
    loop
    {
        if(x_27 < next_5)
        {
        }
        else
        {
            break;
        }
        var _S1461 : u32 = sw_side_0(base_13 + x_27);
        if((((bitcast<u32>((sw_0[_S1461].w))) & (u32(536870912)))) != u32(0))
        {
            i_67 = (bitcast<u32>((sw_0[_S1461 + u32(3)].w)));
        }
        else
        {
            i_67 = u32(4294967295);
        }
        g_sw_key_0[x_27][i32(0)] = i_67;
        x_27 = x_27 + u32(64);
    }
    var _S1462 : bool = lane_1 == u32(0);
    if(_S1462)
    {
        atomicStore(&(g_sw_met_0), rows_3);
    }
    workgroupBarrier();
    if(!fits_0)
    {
        return;
    }
    if(on_3 != u32(0))
    {
        var _S1463 : SwListed_0 = sw_listed_of_0(j_44, on_3 - u32(1));
        var _S1464 : u32 = atomicLoad(&(atom_0[a_sw_0(u32(6))]));
        i_67 = lane_1;
        loop
        {
            if(i_67 < _S1464)
            {
            }
            else
            {
                break;
            }
            var other_4 : SwListed_0 = sw_listed_0(i_67);
            if(!sw_ahead_0(_S1463, other_4))
            {
                i_67 = i_67 + u32(64);
                continue;
            }
            var e_21 : u32 = atomicAdd(&(g_sw_met_0), u32(1));
            if(e_21 < end_3)
            {
                sw_write_near_0(sw_side_0(e_21), k_126, other_4.k_117, other_4.j_35, sw_has_rows_0(other_4.k_117, base_13, next_5, rows_3));
            }
            i_67 = i_67 + u32(64);
        }
    }
    if(_S1462)
    {
        next_5 = sw_beside_first_0(k_126);
    }
    else
    {
        next_5 = u32(0);
    }
    loop
    {
        if(next_5 != u32(0))
        {
        }
        else
        {
            break;
        }
        var l_13 : u32 = sw_beside_0(next_5 - u32(1));
        if(((l_13 >> (u32(31)))) != u32(0))
        {
            x_27 = u32(0);
        }
        else
        {
            x_27 = next_5 + u32(1);
        }
        var l_14 : u32 = (l_13 & (u32(2147483647)));
        if((body_of_0(l_14)) != (body_of_0(k_126)))
        {
            next_5 = x_27;
            continue;
        }
        var e_22 : u32 = atomicAdd(&(g_sw_met_0), u32(1));
        if(e_22 < end_3)
        {
            sw_write_near_0(sw_side_0(e_22), k_126, l_14, work_0[w_carry_0() + l_14] - u32(1), false);
        }
        next_5 = x_27;
    }
    return;
}

fn sw_before_0( x_28 : u32,  y_6 : u32) -> bool
{
    var kx_0 : u32 = (bitcast<u32>((sw_0[x_28 + u32(3)].w)));
    var ky_0 : u32 = (bitcast<u32>((sw_0[y_6 + u32(3)].w)));
    if(kx_0 != ky_0)
    {
        return kx_0 < ky_0;
    }
    var kx_1 : u32 = (bitcast<u32>((sw_0[x_28 + u32(4)].y)));
    var ky_1 : u32 = (bitcast<u32>((sw_0[y_6 + u32(4)].y)));
    if(kx_1 != ky_1)
    {
        return kx_1 < ky_1;
    }
    var w_28 : u32 = u32(0);
    loop
    {
        if(w_28 < u32(3))
        {
        }
        else
        {
            break;
        }
        var px_0 : vec3<u32> = (bitcast<vec3<u32>>((sw_0[x_28 + w_28].xyz)));
        var py_0 : vec3<u32> = (bitcast<vec3<u32>>((sw_0[y_6 + w_28].xyz)));
        var _S1465 : u32 = px_0.x;
        var _S1466 : u32 = py_0.x;
        if(_S1465 != _S1466)
        {
            return _S1465 < _S1466;
        }
        var _S1467 : u32 = px_0.y;
        var _S1468 : u32 = py_0.y;
        if(_S1467 != _S1468)
        {
            return _S1467 < _S1468;
        }
        var _S1469 : u32 = px_0.z;
        var _S1470 : u32 = py_0.z;
        if(_S1469 != _S1470)
        {
            return _S1469 < _S1470;
        }
        w_28 = w_28 + u32(1);
    }
    return false;
}

fn sw_ranks_0( first_9 : u32,  x_29 : u32,  y_7 : u32) -> bool
{
    var a_28 : vec2<u32> = g_sw_key_0[x_29];
    var b_117 : vec2<u32> = g_sw_key_0[y_7];
    var _S1471 : bool;
    if((any(((g_sw_key_0[x_29]) != (g_sw_key_0[y_7])))))
    {
        var _S1472 : u32 = a_28.x;
        var _S1473 : u32 = b_117.x;
        if(_S1472 < _S1473)
        {
            _S1471 = true;
        }
        else
        {
            if(_S1472 == _S1473)
            {
                _S1471 = (a_28.y) < (b_117.y);
            }
            else
            {
                _S1471 = false;
            }
        }
        return _S1471;
    }
    var _S1474 : u32 = sw_side_0(first_9 + x_29);
    var _S1475 : u32 = sw_side_0(first_9 + y_7);
    if(sw_before_0(_S1474, _S1475))
    {
        _S1471 = true;
    }
    else
    {
        if(x_29 < y_7)
        {
            _S1471 = !sw_before_0(_S1475, _S1474);
        }
        else
        {
            _S1471 = false;
        }
    }
    return _S1471;
}

var<workgroup> g_sw_next_0 : array<u32, i32(1024)>;

fn sw_copy_side_0( to_5 : u32,  from_10 : u32)
{
    var w_29 : u32 = u32(0);
    loop
    {
        if(w_29 < u32(13))
        {
        }
        else
        {
            break;
        }
        sw_0[sw_side_0(to_5) + w_29] = sw_0[sw_side_0(from_10) + w_29];
        w_29 = w_29 + u32(1);
    }
    return;
}

fn sw_swap_0( x_30 : u32,  y_8 : u32,  at_x_0 : vec4<f32>,  at_y_0 : vec4<f32>)
{
    sw_0[x_30] = at_y_0;
    sw_0[y_8] = at_x_0;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_sort(@builtin(workgroup_id) group_7 : vec3<u32>, @builtin(local_invocation_index) lane_2 : u32)
{
    var _S1476 : bool;
    var _S1477 : bool;
    var before_1 : u32;
    var y_9 : u32;
    var _S1478 : bool;
    var w_30 : u32;
    var _S1479 : bool;
    var j_45 : u32 = group_7.x;
    var _S1480 : u32 = a_sw_sum_0(j_45) + u32(36);
    var n_21 : u32 = atomicLoad(&(atom_0[_S1480 - u32(2)]));
    var _S1481 : u32 = sw_piece_0(j_45);
    var base_14 : u32 = (bitcast<u32>((sw_0[_S1481 + u32(2)].w)));
    var end_4 : u32 = base_14 + sw_sides_1(_S1481);
    var first_10 : u32 = end_4 - n_21;
    var fits_1 : bool = end_4 <= (params_0.sw_sides_0);
    var e_23 : u32 = base_14 + lane_2;
    loop
    {
        if(fits_1)
        {
            _S1476 = e_23 < end_4;
        }
        else
        {
            _S1476 = false;
        }
        if(_S1476)
        {
        }
        else
        {
            break;
        }
        var _S1482 : u32 = sw_side_0(e_23) + u32(11);
        sw_0[_S1482] = vec4<f32>(0.0f, 0.0f, 0.0f, (bitcast<f32>((j_45))));
        sw_0[_S1482 + u32(1)] = vec4<f32>(0.0f);
        e_23 = e_23 + u32(64);
    }
    if(fits_1)
    {
        _S1476 = n_21 <= u32(1024);
    }
    else
    {
        _S1476 = false;
    }
    var x_31 : u32 = lane_2;
    loop
    {
        if(_S1476)
        {
            _S1477 = x_31 < n_21;
        }
        else
        {
            _S1477 = false;
        }
        if(_S1477)
        {
        }
        else
        {
            break;
        }
        var _S1483 : u32 = sw_side_0(first_10 + x_31);
        g_sw_key_0[x_31] = vec2<u32>((bitcast<u32>((sw_0[_S1483 + u32(3)].w))), (bitcast<u32>((sw_0[_S1483 + u32(4)].y))));
        x_31 = x_31 + u32(64);
    }
    workgroupBarrier();
    if(lane_2 < u32(6))
    {
        atomicStore(&(atom_0[_S1480 - u32(1) - lane_2]), u32(0));
    }
    x_31 = lane_2;
    loop
    {
        if(_S1476)
        {
            _S1477 = x_31 < n_21;
        }
        else
        {
            _S1477 = false;
        }
        if(_S1477)
        {
        }
        else
        {
            break;
        }
        y_9 = u32(0);
        before_1 = u32(0);
        loop
        {
            if(y_9 < n_21)
            {
            }
            else
            {
                break;
            }
            if(y_9 != x_31)
            {
                _S1478 = sw_ranks_0(first_10, y_9, x_31);
            }
            else
            {
                _S1478 = false;
            }
            if(_S1478)
            {
                e_23 = u32(1);
            }
            else
            {
                e_23 = u32(0);
            }
            var before_2 : u32 = before_1 + e_23;
            y_9 = y_9 + u32(1);
            before_1 = before_2;
        }
        g_sw_next_0[before_1] = x_31;
        x_31 = x_31 + u32(64);
    }
    workgroupBarrier();
    x_31 = lane_2;
    loop
    {
        if(_S1476)
        {
            _S1477 = x_31 < n_21;
        }
        else
        {
            _S1477 = false;
        }
        if(_S1477)
        {
        }
        else
        {
            break;
        }
        before_1 = g_sw_next_0[x_31];
        y_9 = u32(0);
        loop
        {
            if(y_9 < n_21)
            {
                _S1478 = before_1 > x_31;
            }
            else
            {
                _S1478 = false;
            }
            if(_S1478)
            {
            }
            else
            {
                break;
            }
            var _S1484 : u32 = g_sw_next_0[before_1];
            var _S1485 : u32 = y_9 + u32(1);
            before_1 = _S1484;
            y_9 = _S1485;
        }
        if(before_1 != x_31)
        {
            _S1479 = true;
        }
        else
        {
            _S1479 = (g_sw_next_0[x_31]) == x_31;
        }
        if(_S1479)
        {
            x_31 = x_31 + u32(64);
            continue;
        }
        var kept_3 : array<vec4<f32>, i32(13)>;
        w_30 = u32(0);
        loop
        {
            if(w_30 < u32(13))
            {
            }
            else
            {
                break;
            }
            kept_3[w_30] = sw_0[sw_side_0(first_10 + x_31) + w_30];
            w_30 = w_30 + u32(1);
        }
        var to_6 : u32 = x_31;
        var i_68 : u32 = u32(0);
        loop
        {
            var _S1486 : bool;
            if(i_68 < n_21)
            {
                _S1486 = (g_sw_next_0[to_6]) != x_31;
            }
            else
            {
                _S1486 = false;
            }
            if(_S1486)
            {
            }
            else
            {
                break;
            }
            sw_copy_side_0(first_10 + to_6, first_10 + g_sw_next_0[to_6]);
            var _S1487 : u32 = g_sw_next_0[to_6];
            var _S1488 : u32 = i_68 + u32(1);
            to_6 = _S1487;
            i_68 = _S1488;
        }
        var w_31 : u32 = u32(0);
        loop
        {
            if(w_31 < u32(13))
            {
            }
            else
            {
                break;
            }
            sw_0[sw_side_0(first_10 + to_6) + w_31] = kept_3[w_31];
            w_31 = w_31 + u32(1);
        }
        x_31 = x_31 + u32(64);
    }
    x_31 = first_10;
    loop
    {
        if(lane_2 == u32(0))
        {
            _S1477 = fits_1;
        }
        else
        {
            _S1477 = false;
        }
        if(_S1477)
        {
            _S1478 = !_S1476;
        }
        else
        {
            _S1478 = false;
        }
        if(_S1478)
        {
            _S1479 = (x_31 + u32(1)) < end_4;
        }
        else
        {
            _S1479 = false;
        }
        if(_S1479)
        {
        }
        else
        {
            break;
        }
        var _S1489 : u32 = x_31 + u32(1);
        before_1 = x_31;
        y_9 = _S1489;
        loop
        {
            if(y_9 < end_4)
            {
            }
            else
            {
                break;
            }
            if(sw_before_0(sw_side_0(y_9), sw_side_0(before_1)))
            {
                before_1 = y_9;
            }
            y_9 = y_9 + u32(1);
        }
        if(before_1 == x_31)
        {
            x_31 = _S1489;
            continue;
        }
        w_30 = u32(0);
        loop
        {
            if(w_30 < u32(13))
            {
            }
            else
            {
                break;
            }
            var _S1490 : u32 = sw_side_0(x_31) + w_30;
            var _S1491 : u32 = sw_side_0(before_1) + w_30;
            sw_swap_0(_S1490, _S1491, sw_0[_S1490], sw_0[_S1491]);
            w_30 = w_30 + u32(1);
        }
        x_31 = _S1489;
    }
    return;
}

fn sw_beside_1() -> u32
{
    var found_0 : u32 = atomicLoad(&(atom_0[a_sw_0(u32(15))]));
    var _S1492 : u32;
    if(found_0 != u32(0))
    {
        _S1492 = min(found_0, params_0.sw_groups_0);
    }
    else
    {
        _S1492 = params_0.sw_groups_0;
    }
    return _S1492;
}

fn sw_tiles_of_0( n_22 : u32) -> u32
{
    var _S1493 : u32 = sw_beside_1();
    var _S1494 : u32 = n_22 + _S1493 - u32(1);
    var _S1495 : u32 = sw_beside_1();
    var _S1496 : u32 = _S1494 / _S1495;
    var per_1 : u32 = clamp(_S1496, u32(24), u32(96));
    var _S1497 : u32 = (n_22 + per_1 - u32(1)) / per_1;
    return _S1497;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_sw_gate(@builtin(global_invocation_id) id_125 : vec3<u32>)
{
    var _S1498 : u32 = a_counters_0();
    var n_23 : u32 = atomicLoad(&(atom_0[_S1498 + u32(19)]));
    var fits_2 : bool;
    if(n_23 <= (params_0.sw_pieces_0))
    {
        var _S1499 : u32 = atomicLoad(&(atom_0[a_sw_0(u32(3))]));
        fits_2 = _S1499 <= (params_0.sw_sides_0);
    }
    else
    {
        fits_2 = false;
    }
    if(fits_2)
    {
        var _S1500 : u32 = atomicLoad(&(atom_0[a_sw_0(u32(2))]));
        fits_2 = _S1500 <= u32(4096);
    }
    else
    {
        fits_2 = false;
    }
    if(!fits_2)
    {
        var _S1501 : u32 = atomicOr(&(atom_0[_S1498 + u32(3)]), u32(512));
    }
    var run_4 : bool;
    if(fits_2)
    {
        run_4 = n_23 > u32(0);
    }
    else
    {
        run_4 = false;
    }
    var _S1502 : u32;
    if(run_4)
    {
        _S1502 = n_23;
    }
    else
    {
        _S1502 = u32(0);
    }
    sw_0[i32(1)][i32(0)] = (bitcast<f32>((_S1502)));
    if(run_4)
    {
        var _S1503 : u32 = atomicLoad(&(atom_0[a_sw_0(u32(3))]));
        _S1502 = _S1503;
    }
    else
    {
        _S1502 = u32(0);
    }
    sw_0[i32(1)][i32(2)] = (bitcast<f32>((_S1502)));
    if(run_4)
    {
        var _S1504 : u32 = sw_tiles_of_0(n_23);
        _S1502 = _S1504;
    }
    else
    {
        _S1502 = u32(0);
    }
    sw_0[i32(1)][i32(3)] = (bitcast<f32>((_S1502)));
    if(run_4)
    {
        var _S1505 : u32 = atomicLoad(&(atom_0[a_sw_0(u32(3))]));
        var _S1506 : u32 = groups_of_0(_S1505, u32(64));
        _S1502 = _S1506;
    }
    else
    {
        _S1502 = u32(0);
    }
    set_args_0(u32(40), _S1502);
    if(run_4)
    {
        var _S1507 : u32 = groups_of_0(n_23, u32(64));
        _S1502 = _S1507;
    }
    else
    {
        _S1502 = u32(0);
    }
    set_args_0(u32(37), _S1502);
    if(run_4)
    {
        var _S1508 : u32 = groups_of_0(cs_rows_0(), u32(64));
        _S1502 = _S1508;
    }
    else
    {
        _S1502 = u32(0);
    }
    set_args_0(u32(38), _S1502);
    return;
}

fn a_sw_ties_0( j_46 : u32) -> u32
{
    return a_sw_out_0(j_46, u32(0)) + u32(15);
}

fn sw_look_0( t_30 : u32,  j_47 : u32)
{
    var _S1509 : u32 = atomicOr(&(atom_0[a_sw_seen_0(t_30, j_47)]), (u32(1) << (((j_47 & (u32(31)))))));
    return;
}

fn sw_enlist_0( t_31 : u32,  e_24 : u32,  joint_0 : bool)
{
    var at_56 : u32 = a_sw_tile_0(t_31);
    var base_15 : u32 = atomicLoad(&(atom_0[at_56 + u32(2)]));
    var _S1510 : u32;
    if(joint_0)
    {
        _S1510 = u32(4);
    }
    else
    {
        _S1510 = u32(5);
    }
    var n_24 : u32 = atomicAdd(&(atom_0[at_56 + _S1510]), u32(1));
    if(joint_0)
    {
        _S1510 = base_15 + n_24;
    }
    else
    {
        var _S1511 : u32 = atomicLoad(&(atom_0[at_56 + u32(3)]));
        _S1510 = base_15 + _S1511 - u32(1) - n_24;
    }
    atomicStore(&(atom_0[a_sw_list_0(_S1510)]), e_24);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_twin(@builtin(global_invocation_id) id_126 : vec3<u32>)
{
    var e_25 : u32 = id_126.x;
    if(e_25 >= (bitcast<u32>((sw_0[i32(1)].z))))
    {
        return;
    }
    var o_20 : u32 = sw_side_0(e_25);
    var tag_0 : u32 = (bitcast<u32>((sw_0[o_20].w)));
    var _S1512 : u32 = o_20 + u32(11);
    var i_69 : u32 = (bitcast<u32>((sw_0[_S1512].w)));
    var j_48 : u32 = (tag_0 & (u32(268435455)));
    var at_57 : u32 = sw_piece_0(i_69);
    var pb_8 : u32 = sw_piece_0(j_48);
    var joint_1 : bool = ((tag_0 & (u32(536870912)))) == u32(0);
    var near_2 : bool = ((tag_0 & (u32(1610612736)))) == u32(1610612736);
    var held_3 : bool = ((tag_0 & (u32(268435456)))) != u32(0);
    var tile_0 : u32 = atomicLoad(&(atom_0[a_sw_ties_0(i_69)]));
    var its_0 : u32 = atomicLoad(&(atom_0[a_sw_ties_0(j_48)]));
    var both_0 : bool;
    if((sw_0[at_57].w) == 0.0f)
    {
        both_0 = true;
    }
    else
    {
        if(near_2)
        {
            both_0 = (sw_0[o_20].y) != 0.0f;
        }
        else
        {
            both_0 = false;
        }
    }
    if(both_0)
    {
        return;
    }
    var _S1513 : bool = !held_3;
    if(_S1513)
    {
        both_0 = its_0 == tile_0;
    }
    else
    {
        both_0 = false;
    }
    var _S1514 : bool;
    if(both_0)
    {
        _S1514 = ((tag_0 & (u32(2147483648)))) == u32(0);
    }
    else
    {
        _S1514 = false;
    }
    if(_S1514)
    {
        return;
    }
    if(its_0 != tile_0)
    {
        sw_look_0(tile_0, j_48);
        if(_S1513)
        {
            sw_look_0(its_0, i_69);
        }
    }
    var twin_0 : u32;
    if(both_0)
    {
        var _S1515 : u32;
        if(joint_1)
        {
            _S1515 = (bitcast<u32>((sw_0[o_20 + u32(3)].w)));
        }
        else
        {
            _S1515 = (bitcast<u32>((sw_0[at_57 + u32(5)].w)));
        }
        var _S1516 : u32 = (tag_0 & (u32(3758096384)));
        if(!joint_1)
        {
            both_0 = !near_2;
        }
        else
        {
            both_0 = false;
        }
        var before_3 : u32;
        if(both_0)
        {
            var _S1517 : u32 = (bitcast<u32>((sw_0[at_57 + u32(2)].w)));
            twin_0 = e_25;
            before_3 = u32(0);
            loop
            {
                if(twin_0 > _S1517)
                {
                }
                else
                {
                    break;
                }
                var _S1518 : u32 = twin_0 - u32(1);
                var p_36 : u32 = sw_side_0(_S1518);
                if((((bitcast<u32>((sw_0[p_36].w))) & (u32(1610612736)))) != u32(536870912))
                {
                    both_0 = true;
                }
                else
                {
                    both_0 = (bitcast<u32>((sw_0[p_36 + u32(3)].w))) != (bitcast<u32>((sw_0[o_20 + u32(3)].w)));
                }
                if(both_0)
                {
                    break;
                }
                var _S1519 : u32 = before_3 + u32(1);
                twin_0 = _S1518;
                before_3 = _S1519;
            }
        }
        else
        {
            before_3 = u32(0);
        }
        var first_11 : u32 = (bitcast<u32>((sw_0[pb_8 + u32(2)].w)));
        var _S1520 : u32 = first_11 + sw_sides_1(pb_8);
        twin_0 = u32(0);
        var y_10 : u32 = first_11;
        loop
        {
            if(y_10 < _S1520)
            {
                both_0 = twin_0 == u32(0);
            }
            else
            {
                both_0 = false;
            }
            if(both_0)
            {
            }
            else
            {
                break;
            }
            var p_37 : u32 = sw_side_0(y_10);
            var t_32 : u32 = (bitcast<u32>((sw_0[p_37].w)));
            if((bitcast<u32>((sw_0[p_37 + u32(3)].w))) != _S1515)
            {
                _S1514 = true;
            }
            else
            {
                if(joint_1)
                {
                    _S1514 = ((t_32 & (u32(536870912)))) != u32(0);
                }
                else
                {
                    _S1514 = ((t_32 & (u32(3758096384)))) != ((_S1516 ^ (u32(2147483648))));
                }
            }
            if(_S1514)
            {
                y_10 = y_10 + u32(1);
                continue;
            }
            var twin_1 : u32;
            if(before_3 == u32(0))
            {
                twin_1 = y_10 + u32(1);
            }
            else
            {
                twin_1 = twin_0;
            }
            var _S1521 : u32 = before_3 - u32(1);
            twin_0 = twin_1;
            before_3 = _S1521;
            y_10 = y_10 + u32(1);
        }
        if(twin_0 == u32(0))
        {
            var _S1522 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(512));
            return;
        }
    }
    else
    {
        twin_0 = u32(0);
    }
    if(joint_1)
    {
        sw_0[_S1512 + u32(1)][i32(3)] = (bitcast<f32>((twin_0)));
    }
    else
    {
        if(near_2)
        {
            sw_0[o_20 + u32(3)][i32(0)] = (bitcast<f32>((twin_0)));
        }
        else
        {
            sw_0[o_20 + u32(5)][i32(0)] = (bitcast<f32>((twin_0)));
        }
    }
    sw_enlist_0(tile_0, e_25, joint_1);
    return;
}

fn sw_tiles_0() -> u32
{
    return (bitcast<u32>((sw_0[i32(1)].w)));
}

fn sw_pieces_1() -> u32
{
    return (bitcast<u32>((sw_0[i32(1)].x)));
}

fn sw_work_0( j_49 : u32) -> u32
{
    var sides_0 : u32 = (bitcast<u32>((sw_0[sw_piece_0(j_49) + u32(4)].w)));
    return ((sides_0 & (u32(65535)))) + u32(4) * ((sides_0 >> (u32(16))));
}

var<workgroup> g_sw_share_0 : array<u32, i32(256)>;

fn sw_weight_0( j_50 : u32,  least_0 : u32,  most_1 : u32) -> u32
{
    return least_0 + min(sw_work_0(j_50), most_1);
}

var<workgroup> g_sw_first_0 : array<u32, i32(353)>;

var<workgroup> g_sw_sides_0 : array<u32, i32(352)>;

fn sw_movers_0() -> u32
{
    return (bitcast<u32>((sw_0[i32(1)].y)));
}

fn a_sw_hits_0( t_33 : u32,  copy_2 : u32,  m_21 : u32) -> u32
{
    return a_sw_out_0(params_0.sw_pieces_0, u32(0)) + u32(8) * (u32(128) * (u32(2) * t_33 + copy_2) + m_21);
}

@compute
@workgroup_size(256, 1, 1)
fn fr_sw_tiles(@builtin(local_invocation_index) lane_3 : u32)
{
    var j_51 : u32;
    var sides_1 : u32;
    var w_32 : u32;
    var _S1523 : u32 = min(sw_tiles_0(), u32(352));
    var n_25 : u32 = sw_pieces_1();
    var mine_0 : u32 = (n_25 + u32(256) - u32(1)) / u32(256);
    var _S1524 : u32 = min(lane_3 * mine_0, n_25);
    var _S1525 : u32 = min(_S1524 + mine_0, n_25);
    var j_52 : u32 = _S1524;
    var share_0 : u32 = u32(0);
    loop
    {
        if(j_52 < _S1525)
        {
        }
        else
        {
            break;
        }
        var share_1 : u32 = share_0 + sw_work_0(j_52);
        j_52 = j_52 + u32(1);
        share_0 = share_1;
    }
    g_sw_share_0[lane_3] = share_0;
    workgroupBarrier();
    var l_15 : u32 = u32(0);
    var all_0 : u32 = u32(0);
    loop
    {
        if(l_15 < u32(256))
        {
        }
        else
        {
            break;
        }
        var all_1 : u32 = all_0 + g_sw_share_0[l_15];
        l_15 = l_15 + u32(1);
        all_0 = all_1;
    }
    var _S1526 : u32 = all_0 / max(n_25, u32(1));
    var most_2 : u32 = u32(4) * _S1526 + u32(4);
    var _S1527 : bool;
    if(_S1523 > u32(1))
    {
        _S1527 = (u32(95) * _S1523) > n_25;
    }
    else
    {
        _S1527 = false;
    }
    var least_1 : u32;
    if(_S1527)
    {
        var _S1528 : u32 = all_0 / (u32(95) * _S1523 - n_25);
        var _S1529 : u32 = most_2 * _S1523 / max(n_25 - _S1523, u32(1));
        least_1 = max(_S1528, _S1529) + u32(1);
    }
    else
    {
        least_1 = u32(1);
    }
    if(_S1523 <= u32(1))
    {
        _S1527 = true;
    }
    else
    {
        _S1527 = (u32(95) * _S1523) <= n_25;
    }
    if(_S1527)
    {
        _S1527 = true;
    }
    else
    {
        _S1527 = least_1 > (u32(2) * most_2);
    }
    var most_3 : u32;
    if(_S1527)
    {
        least_1 = u32(1);
        most_3 = u32(0);
    }
    else
    {
        most_3 = most_2;
    }
    j_52 = _S1524;
    share_0 = u32(0);
    loop
    {
        if(j_52 < _S1525)
        {
        }
        else
        {
            break;
        }
        var share_2 : u32 = share_0 + sw_weight_0(j_52, least_1, most_3);
        j_52 = j_52 + u32(1);
        share_0 = share_2;
    }
    workgroupBarrier();
    g_sw_share_0[lane_3] = share_0;
    if(lane_3 == u32(0))
    {
        g_sw_first_0[_S1523] = n_25;
    }
    workgroupBarrier();
    l_15 = u32(0);
    var before_4 : u32 = u32(0);
    all_0 = u32(0);
    loop
    {
        if(l_15 < u32(256))
        {
        }
        else
        {
            break;
        }
        if(l_15 < lane_3)
        {
            j_52 = g_sw_share_0[l_15];
        }
        else
        {
            j_52 = u32(0);
        }
        var before_5 : u32 = before_4 + j_52;
        var all_2 : u32 = all_0 + g_sw_share_0[l_15];
        l_15 = l_15 + u32(1);
        before_4 = before_5;
        all_0 = all_2;
    }
    if(_S1524 < _S1525)
    {
        _S1527 = _S1524 != u32(0);
    }
    else
    {
        _S1527 = false;
    }
    var last_1 : u32;
    if(_S1527)
    {
        var _S1530 : u32 = (before_4 - sw_weight_0(_S1524 - u32(1), least_1, most_3)) * _S1523 / all_0;
        last_1 = _S1530;
    }
    else
    {
        last_1 = u32(4294967295);
    }
    j_52 = _S1524;
    loop
    {
        if(j_52 < _S1525)
        {
        }
        else
        {
            break;
        }
        var t_34 : u32 = before_4 * _S1523 / all_0;
        if(t_34 != last_1)
        {
            g_sw_first_0[t_34] = j_52;
        }
        atomicStore(&(atom_0[a_sw_ties_0(j_52)]), t_34);
        var before_6 : u32 = before_4 + sw_weight_0(j_52, least_1, most_3);
        var _S1531 : u32 = j_52 + u32(1);
        last_1 = t_34;
        j_52 = _S1531;
        before_4 = before_6;
    }
    workgroupBarrier();
    var t_35 : u32 = lane_3;
    loop
    {
        if(t_35 < _S1523)
        {
        }
        else
        {
            break;
        }
        var first_12 : u32 = g_sw_first_0[t_35];
        var end_5 : u32 = g_sw_first_0[t_35 + u32(1)];
        if(t_35 == u32(0))
        {
            j_52 = u32(1);
        }
        else
        {
            j_52 = u32(0);
        }
        j_51 = first_12;
        sides_1 = u32(0);
        var struck_4 : u32 = j_52;
        loop
        {
            if(j_51 < end_5)
            {
            }
            else
            {
                break;
            }
            var _S1532 : u32 = sw_piece_0(j_51);
            var sides_2 : u32 = sides_1 + sw_sides_1(_S1532);
            var _S1533 : u32 = a_sw_mask_0((bitcast<u32>((sw_0[_S1532 + u32(5)].y))));
            w_32 = u32(0);
            loop
            {
                if(w_32 < u32(4))
                {
                }
                else
                {
                    break;
                }
                var _S1534 : u32 = atomicLoad(&(atom_0[_S1533 + w_32]));
                if(_S1534 != u32(0))
                {
                    share_0 = u32(1);
                }
                else
                {
                    share_0 = u32(0);
                }
                var struck_5 : u32 = (struck_4 | (share_0));
                w_32 = w_32 + u32(1);
                struck_4 = struck_5;
            }
            j_51 = j_51 + u32(1);
            sides_1 = sides_2;
        }
        g_sw_sides_0[t_35] = sides_1;
        var at_58 : u32 = a_sw_tile_0(t_35);
        atomicStore(&(atom_0[at_58]), u32(0));
        atomicStore(&(atom_0[at_58 + u32(1)]), (bitcast<u32>((sw_0[i32(0)].y))));
        atomicStore(&(atom_0[at_58 + u32(3)]), sides_1);
        atomicStore(&(atom_0[at_58 + u32(4)]), u32(0));
        atomicStore(&(atom_0[at_58 + u32(5)]), u32(0));
        atomicStore(&(atom_0[at_58 + u32(6)]), u32(0));
        atomicStore(&(atom_0[at_58 + u32(7)]), (((struck_4 | ((((end_5 - first_12) << (u32(1))))))) | (((first_12 << (u32(8)))))));
        var i_70 : u32 = u32(0);
        loop
        {
            if(i_70 < u32(2))
            {
            }
            else
            {
                break;
            }
            if(i_70 == u32(0))
            {
                share_0 = sw_parity_0(u32(0));
            }
            else
            {
                share_0 = u32(2147483648);
            }
            atomicStore(&(atom_0[at_58 + u32(8) + i_70]), share_0);
            i_70 = i_70 + u32(1);
        }
        w_32 = u32(0);
        loop
        {
            if(w_32 < (sw_seen_words_0()))
            {
            }
            else
            {
                break;
            }
            atomicStore(&(atom_0[a_sw_seen_0(t_35, u32(0)) + w_32]), u32(0));
            w_32 = w_32 + u32(1);
        }
        var m_22 : u32 = u32(0);
        loop
        {
            if(m_22 < (u32(8) * sw_movers_0()))
            {
            }
            else
            {
                break;
            }
            atomicStore(&(atom_0[a_sw_hits_0(t_35, u32(0), u32(0)) + m_22]), u32(2147483648));
            atomicStore(&(atom_0[a_sw_hits_0(t_35, u32(1), u32(0)) + m_22]), u32(2147483648));
            m_22 = m_22 + u32(1);
        }
        t_35 = t_35 + u32(256);
    }
    workgroupBarrier();
    t_35 = lane_3;
    loop
    {
        if(t_35 < _S1523)
        {
        }
        else
        {
            break;
        }
        j_51 = u32(0);
        sides_1 = u32(0);
        loop
        {
            if(j_51 < t_35)
            {
            }
            else
            {
                break;
            }
            var base_16 : u32 = sides_1 + g_sw_sides_0[j_51];
            j_51 = j_51 + u32(1);
            sides_1 = base_16;
        }
        atomicStore(&(atom_0[a_sw_tile_0(t_35) + u32(2)]), sides_1);
        t_35 = t_35 + u32(256);
    }
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn fr_sw_beside()
{
    var _S1535 : u32 = min(sw_tiles_0(), u32(352));
    var least_2 : u32 = params_0.sw_steps_0;
    var t_36 : u32 = u32(0);
    loop
    {
        if(t_36 < _S1535)
        {
        }
        else
        {
            break;
        }
        var _S1536 : u32 = a_sw_tile_0(t_36);
        var _S1537 : u32 = atomicLoad(&(atom_0[_S1536 + u32(1)]));
        if(((bitcast<f32>((_S1537))) + sw_0[i32(0)].x) <= (sw_0[i32(0)].z + 0.5f * sw_0[i32(0)].x))
        {
            var _S1538 : u32 = atomicLoad(&(atom_0[_S1536]));
            least_2 = min(least_2, _S1538);
        }
        t_36 = t_36 + u32(1);
    }
    var _S1539 : bool;
    if(least_2 < (params_0.sw_steps_0))
    {
        _S1539 = (params_0.sw_film_0) == u32(0);
    }
    else
    {
        _S1539 = false;
    }
    if(_S1539)
    {
        var _S1540 : u32 = atomicLoad(&(atom_0[a_sw_0(u32(14))]));
        _S1539 = least_2 < (_S1540 + u32(32));
    }
    else
    {
        _S1539 = false;
    }
    if(_S1539)
    {
        var _S1541 : u32 = sw_beside_1();
        atomicStore(&(atom_0[a_sw_0(u32(15))]), max(min(_S1541, _S1535) * u32(5) / u32(8), u32(1)));
    }
    atomicStore(&(atom_0[a_sw_0(u32(14))]), least_2);
    var _S1542 : u32 = atomicAdd(&(atom_0[a_sw_0(u32(13))]), u32(1));
    return;
}

var<workgroup> g_group_uniform4_0 : vec4<u32>;

fn group_uniform4_0( value_7 : vec4<u32>,  thread_8 : u32) -> vec4<u32>
{
    if(thread_8 == u32(0))
    {
        g_group_uniform4_0 = value_7;
    }
    var _S1543 : vec4<u32> = (workgroupUniformLoad(&((g_group_uniform4_0))));
    return _S1543;
}

struct SwLine_0
{
     v_37 : vec3<f32>,
     spin_1 : f32,
     off_3 : vec3<f32>,
     far_1 : f32,
     may_0 : vec2<f32>,
};

fn SwLine_x24init_0( v_38 : vec3<f32>,  spin_2 : f32,  off_4 : vec3<f32>,  far_2 : f32,  may_1 : vec2<f32>) -> SwLine_0
{
    var _S1544 : SwLine_0;
    _S1544.v_37 = v_38;
    _S1544.spin_1 = spin_2;
    _S1544.off_3 = off_4;
    _S1544.far_1 = far_2;
    _S1544.may_0 = may_1;
    return _S1544;
}

struct SwPiece_0
{
     rest_1 : vec3<f32>,
     inv_mass_16 : f32,
     half_8 : vec3<f32>,
     modulus_3 : f32,
     inv_inertia_2 : vec3<f32>,
     first_13 : u32,
     box_4 : Quat_0,
     centre_7 : vec3<f32>,
     sides_3 : u32,
};

fn sw_piece_of_0( at_59 : u32) -> SwPiece_0
{
    var _S1545 : vec4<f32> = load_fixed_0(at_59);
    var _S1546 : vec4<f32> = load_fixed_0(at_59 + u32(1));
    var _S1547 : vec4<f32> = load_fixed_0(at_59 + u32(2));
    var _S1548 : vec4<f32> = load_fixed_0(at_59 + u32(3));
    var _S1549 : vec4<f32> = load_fixed_0(at_59 + u32(4));
    var p_38 : SwPiece_0;
    p_38.rest_1 = _S1545.xyz;
    p_38.inv_mass_16 = _S1545.w;
    p_38.half_8 = _S1546.xyz;
    p_38.modulus_3 = _S1546.w;
    p_38.inv_inertia_2 = _S1547.xyz;
    p_38.first_13 = (bitcast<u32>((_S1547.w)));
    p_38.box_4 = quat_of_0(_S1548);
    p_38.centre_7 = _S1549.xyz;
    p_38.sides_3 = (bitcast<u32>((_S1549.w)));
    return p_38;
}

var<workgroup> g_sw_light_0 : array<vec2<f32>, i32(96)>;

fn sw_motion_0( at_60 : u32) -> SwMotion_0
{
    var m_23 : SwMotion_0;
    m_23.u_21 = sw_0[at_60].xyz;
    m_23.t_26 = sw_0[at_60].w;
    m_23.q_53 = quat_of_0(sw_0[at_60 + u32(1)]);
    var _S1550 : u32 = at_60 + u32(2);
    m_23.v_29 = sw_0[_S1550].xyz;
    m_23.far_0 = sw_0[_S1550].w;
    m_23.w_25 = sw_0[at_60 + u32(3)].xyz;
    return m_23;
}

var<workgroup> g_sw_place_0 : array<vec4<f32>, i32(256)>;

var<workgroup> g_sw_turn_0 : array<vec4<f32>, i32(224)>;

var<workgroup> g_sw_going_0 : array<vec4<f32>, i32(224)>;

var<workgroup> g_sw_spin_0 : array<vec2<f32>, i32(224)>;

fn sw_keep_0( place_0 : u32,  m_24 : SwMotion_0,  w_33 : f32)
{
    g_sw_place_0[place_0] = vec4<f32>(m_24.u_21, w_33);
    g_sw_turn_0[place_0] = quat_vec_0(m_24.q_53);
    g_sw_going_0[place_0] = vec4<f32>(m_24.v_29, m_24.w_25.x);
    g_sw_spin_0[place_0] = m_24.w_25.yz;
    return;
}

var<workgroup> g_sw_from_0 : array<u32, i32(96)>;

var<workgroup> g_sw_stray_0 : array<vec2<f32>, i32(96)>;

fn sw_line_stray_0( x_32 : SwLine_0,  m_25 : SwMotion_0,  rest_2 : f32) -> vec2<f32>
{
    return vec2<f32>(x_32.may_0.x + (length(x_32.off_3) + length(m_25.v_29 - x_32.v_37) * rest_2) * 1.0010000467300415f, x_32.may_0.y + max(- x_32.far_1, 0.0f) + max(x_32.spin_1 - length(m_25.w_25), 0.0f) * rest_2 * 1.0010000467300415f);
}

var<workgroup> g_sw_acc_0 : array<atomic<u32>, i32(768)>;

fn sw_take_hits_0( at_61 : u32,  m_26 : u32)
{
    var _S1551 : u32 = atomicOr(&(atom_0[at_61 + u32(6)]), u32(0));
    var i_71 : u32 = u32(0);
    loop
    {
        if(i_71 < u32(6))
        {
        }
        else
        {
            break;
        }
        var _S1552 : u32 = atomicOr(&(atom_0[at_61 + i_71]), u32(0));
        var _S1553 : u32 = atomicAdd(&(g_sw_acc_0[u32(6) * m_26 + i_71]), (((_S1552 & (u32(2147483647)))) | (((((((_S1551 >> (i_71))) & (u32(1)))) << (u32(31)))))));
        i_71 = i_71 + u32(1);
    }
    return;
}

var<workgroup> g_sw_stuck_0 : atomic<u32>;

var<workgroup> g_sw_stuck_too_0 : atomic<u32>;

var<workgroup> g_sw_strayed_0 : atomic<u32>;

var<workgroup> g_sw_need_0 : array<atomic<u32>, i32(32)>;

var<workgroup> g_sw_pull_0 : array<vec2<u32>, i32(1080)>;

var<workgroup> g_sw_list_0 : array<u32, i32(256)>;

struct SwTile_0
{
     id_127 : u32,
     first_14 : u32,
     count_8 : u32,
     beyond_0 : u32,
     sides_4 : u32,
     others_0 : u32,
     outs_0 : u32,
     hits_0 : u32,
     tiles_0 : u32,
     s_68 : u32,
     t_37 : f32,
};

fn sw_end_of_0( k_127 : SwTile_0,  j_53 : u32,  strikers_2 : u32) -> u32
{
    var place_1 : u32 = j_53 - k_127.first_14;
    var place_2 : u32;
    if(place_1 >= (k_127.count_8))
    {
        place_2 = k_127.count_8 + strikers_2 + g_sw_pull_0[(j_53 >> (u32(5)))].y + countOneBits(((g_sw_pull_0[(j_53 >> (u32(5)))].x) & ((((u32(1) << (((j_53 & (u32(31))))))) - u32(1)))));
    }
    else
    {
        place_2 = place_1;
    }
    return (place_2 | (((j_53 << (u32(16))))));
}

fn sw_twin_0( o_21 : u32,  tag_1 : u32) -> u32
{
    var _S1554 : f32;
    if(((tag_1 & (u32(536870912)))) == u32(0))
    {
        _S1554 = sw_0[o_21 + u32(11) + u32(1)].w;
    }
    else
    {
        if(((tag_1 & (u32(1610612736)))) == u32(1610612736))
        {
            _S1554 = sw_0[o_21 + u32(3)].x;
        }
        else
        {
            _S1554 = sw_0[o_21 + u32(5)].x;
        }
    }
    return (bitcast<u32>((_S1554)));
}

var<workgroup> g_sw_sum_0 : array<atomic<u32>, i32(1152)>;

fn sw_sum_none_0( place_3 : u32)
{
    var _S1555 : u32 = u32(12) * place_3;
    atomicStore(&(g_sw_sum_0[_S1555]), u32(2147483648));
    var _S1556 : u32 = _S1555 + u32(6);
    atomicStore(&(g_sw_sum_0[_S1556]), u32(0));
    atomicStore(&(g_sw_sum_0[_S1555 + u32(1)]), u32(2147483648));
    atomicStore(&(g_sw_sum_0[_S1556 + u32(1)]), u32(0));
    atomicStore(&(g_sw_sum_0[_S1555 + u32(2)]), u32(2147483648));
    atomicStore(&(g_sw_sum_0[_S1556 + u32(2)]), u32(0));
    atomicStore(&(g_sw_sum_0[_S1555 + u32(3)]), u32(2147483648));
    atomicStore(&(g_sw_sum_0[_S1556 + u32(3)]), u32(0));
    atomicStore(&(g_sw_sum_0[_S1555 + u32(4)]), u32(2147483648));
    atomicStore(&(g_sw_sum_0[_S1556 + u32(4)]), u32(0));
    atomicStore(&(g_sw_sum_0[_S1555 + u32(5)]), u32(2147483648));
    atomicStore(&(g_sw_sum_0[_S1556 + u32(5)]), u32(0));
    return;
}

struct SwHots_0
{
     meets_0 : u32,
     from_11 : u32,
     touched_0 : u32,
     ways_0 : u32,
     end_6 : u32,
};

fn SwHots_x24init_0( meets_1 : u32,  from_12 : u32,  touched_1 : u32,  ways_1 : u32,  end_7 : u32) -> SwHots_0
{
    var _S1557 : SwHots_0;
    _S1557.meets_0 = meets_1;
    _S1557.from_11 = from_12;
    _S1557.touched_0 = touched_1;
    _S1557.ways_0 = ways_1;
    _S1557.end_6 = end_7;
    return _S1557;
}

struct SwPair_0
{
     lay_0 : vec3<f32>,
     room_3 : f32,
     reach_1 : f32,
     a_29 : u32,
     b_118 : u32,
     side_17 : u32,
};

fn SwPair_x24init_0( lay_1 : vec3<f32>,  room_4 : f32,  reach_2 : f32,  a_30 : u32,  b_119 : u32,  side_18 : u32) -> SwPair_0
{
    var _S1558 : SwPair_0;
    _S1558.lay_0 = lay_1;
    _S1558.room_3 = room_4;
    _S1558.reach_1 = reach_2;
    _S1558.a_29 = a_30;
    _S1558.b_118 = b_119;
    _S1558.side_17 = side_18;
    return _S1558;
}

struct SwHot_0
{
     pair_0 : SwPair_0,
     at_62 : u32,
     points_0 : bool,
     fresh_0 : bool,
     ahead_1 : vec2<f32>,
     set_0 : u32,
     part_0 : u32,
     parts_1 : u32,
};

fn SwHot_x24init_0( pair_1 : SwPair_0,  at_63 : u32,  points_1 : bool,  fresh_1 : bool,  ahead_2 : vec2<f32>,  set_1 : u32,  part_1 : u32,  parts_2 : u32) -> SwHot_0
{
    var _S1559 : SwHot_0;
    _S1559.pair_0 = pair_1;
    _S1559.at_62 = at_63;
    _S1559.points_0 = points_1;
    _S1559.fresh_0 = fresh_1;
    _S1559.ahead_1 = ahead_2;
    _S1559.set_0 = set_1;
    _S1559.part_0 = part_1;
    _S1559.parts_1 = parts_2;
    return _S1559;
}

fn sw_tell_strayed_0( k_128 : SwTile_0)
{
    var _S1560 : u32 = atomicLoad(&(g_sw_strayed_0));
    var _S1561 : u32 = atomicExchange(&(atom_0[k_128.tiles_0 + u32(10) * k_128.id_127 + u32(8) + (((k_128.s_68) & (u32(1))))]), (((_S1560 & (u32(1)))) | ((sw_parity_0(k_128.s_68)))));
    return;
}

fn sw_needed_0( i_72 : u32) -> bool
{
    var _S1562 : bool;
    if(i_72 >= u32(1024))
    {
        _S1562 = true;
    }
    else
    {
        var _S1563 : u32 = atomicLoad(&(g_sw_need_0[(i_72 >> (u32(5)))]));
        _S1562 = ((((_S1563 >> (((i_72 & (u32(31))))))) & (u32(1)))) != u32(0);
    }
    return _S1562;
}

fn a_sw_out_at_0( k_129 : SwTile_0,  j_54 : u32,  copy_3 : u32) -> u32
{
    return k_129.outs_0 + u32(16) * (u32(2) * j_54 + copy_3);
}

fn sw_unrounded_0( x_33 : u32) -> f32
{
    return (bitcast<f32>((((x_33 + u32(864)) << (u32(20))))));
}

fn sw_take_motion_0( at_64 : u32,  mark_8 : u32,  patience_0 : u32,  t_38 : f32,  m_27 : ptr<function, SwMotion_0>,  stray_1 : ptr<function, vec2<f32>>) -> bool
{
    var i_73 : u32;
    var x_34 : array<u32, i32(14)>;
    var there_0 : bool = false;
    var tops_2 : u32 = u32(0);
    var look_0 : u32 = u32(0);
    loop
    {
        var _S1564 : bool;
        if(look_0 < patience_0)
        {
            _S1564 = !there_0;
        }
        else
        {
            _S1564 = false;
        }
        if(_S1564)
        {
        }
        else
        {
            break;
        }
        var _S1565 : u32 = atomicOr(&(atom_0[at_64 + u32(14)]), u32(0));
        var _S1566 : u32 = (_S1565 ^ (mark_8));
        i_73 = u32(0);
        var wrong_0 : u32 = _S1566;
        loop
        {
            if(i_73 < u32(14))
            {
            }
            else
            {
                break;
            }
            var _S1567 : u32 = atomicOr(&(atom_0[at_64 + i_73]), u32(0));
            x_34[i_73] = _S1567;
            var wrong_1 : u32 = (wrong_0 | (((_S1567 ^ (mark_8)))));
            i_73 = i_73 + u32(1);
            wrong_0 = wrong_1;
        }
        var _S1568 : bool = ((wrong_0 & (u32(2147483648)))) == u32(0);
        var _S1569 : u32 = look_0 + u32(1);
        there_0 = _S1568;
        tops_2 = _S1565;
        look_0 = _S1569;
    }
    i_73 = u32(0);
    loop
    {
        if(i_73 < u32(14))
        {
        }
        else
        {
            break;
        }
        x_34[i_73] = ((((x_34[i_73]) & (u32(2147483647)))) | (((((((tops_2 >> (i_73))) & (u32(1)))) << (u32(31))))));
        i_73 = i_73 + u32(1);
    }
    (*m_27).u_21 = vec3<f32>((bitcast<f32>((x_34[i32(0)]))), (bitcast<f32>((x_34[i32(1)]))), (bitcast<f32>((x_34[i32(2)]))));
    (*m_27).far_0 = (bitcast<f32>((x_34[i32(3)])));
    (*m_27).q_53 = quat_of_0(vec4<f32>((bitcast<f32>((x_34[i32(4)]))), (bitcast<f32>((x_34[i32(5)]))), (bitcast<f32>((x_34[i32(6)]))), (bitcast<f32>((x_34[i32(7)])))));
    (*m_27).v_29 = vec3<f32>((bitcast<f32>((x_34[i32(8)]))), (bitcast<f32>((x_34[i32(9)]))), (bitcast<f32>((x_34[i32(10)]))));
    (*m_27).w_25 = vec3<f32>((bitcast<f32>((x_34[i32(11)]))), (bitcast<f32>((x_34[i32(12)]))), (bitcast<f32>((x_34[i32(13)]))));
    (*m_27).t_26 = t_38;
    (*stray_1) = vec2<f32>(sw_unrounded_0((((tops_2 >> (u32(14)))) & (u32(255)))), sw_unrounded_0((((tops_2 >> (u32(22)))) & (u32(255)))));
    return there_0;
}

var<workgroup> g_sw_need_before_0 : array<u32, i32(33)>;

fn sw_needed_before_0( i_74 : u32) -> u32
{
    if(i_74 >= u32(1024))
    {
        return g_sw_need_before_0[u32(32)] + i_74 - u32(1024);
    }
    var _S1570 : u32 = (i_74 >> (u32(5)));
    var _S1571 : u32 = g_sw_need_before_0[_S1570];
    var _S1572 : u32 = atomicLoad(&(g_sw_need_0[_S1570]));
    return _S1571 + countOneBits((_S1572 & ((((u32(1) << (((i_74 & (u32(31))))))) - u32(1)))));
}

fn sw_beyond_at_0( k_130 : SwTile_0,  place_4 : u32) -> u32
{
    return k_130.beyond_0 + u32(4) * (place_4 - u32(224));
}

fn sw_keep_place_0( k_131 : SwTile_0,  place_5 : u32,  u_24 : vec4<f32>)
{
    if(place_5 < u32(256))
    {
        g_sw_place_0[place_5] = u_24;
    }
    else
    {
        sw_0[sw_beyond_at_0(k_131, place_5)] = u_24;
    }
    return;
}

fn sw_keep_other_0( k_132 : SwTile_0,  place_6 : u32,  m_28 : SwMotion_0)
{
    sw_keep_place_0(k_132, place_6, vec4<f32>(m_28.u_21, m_28.far_0));
    if(place_6 < u32(224))
    {
        g_sw_turn_0[place_6] = quat_vec_0(m_28.q_53);
        g_sw_going_0[place_6] = vec4<f32>(m_28.v_29, m_28.w_25.x);
        g_sw_spin_0[place_6] = m_28.w_25.yz;
        return;
    }
    var at_65 : u32 = sw_beyond_at_0(k_132, place_6);
    sw_0[at_65 + u32(1)] = quat_vec_0(m_28.q_53);
    sw_0[at_65 + u32(2)] = vec4<f32>(m_28.v_29, 0.0f);
    sw_0[at_65 + u32(3)] = vec4<f32>(m_28.w_25, 0.0f);
    return;
}

fn sw_await_0( at_66 : u32,  count_9 : u32,  mark_9 : u32,  patience_1 : u32) -> bool
{
    var look_1 : u32 = u32(0);
    loop
    {
        if(look_1 < patience_1)
        {
        }
        else
        {
            break;
        }
        var i_75 : u32 = u32(0);
        var wrong_2 : u32 = u32(0);
        loop
        {
            if(i_75 < count_9)
            {
            }
            else
            {
                break;
            }
            var _S1573 : u32 = atomicOr(&(atom_0[at_66 + i_75]), u32(0));
            var wrong_3 : u32 = (wrong_2 | (((_S1573 ^ (mark_9)))));
            i_75 = i_75 + u32(1);
            wrong_2 = wrong_3;
        }
        if(((wrong_2 & (u32(2147483648)))) == u32(0))
        {
            return true;
        }
        look_1 = look_1 + u32(1);
    }
    return false;
}

fn a_sw_hits_at_0( k_133 : SwTile_0,  t_39 : u32,  copy_4 : u32,  m_29 : u32) -> u32
{
    return k_133.hits_0 + u32(8) * (u32(128) * (u32(2) * t_39 + copy_4) + m_29);
}

var<workgroup> g_sw_hot_0 : array<atomic<u32>, i32(3)>;

struct SwAhead_0
{
     place_7 : vec4<f32>,
     v_39 : vec4<f32>,
};

fn sw_ahead_1( m_30 : SwMotion_0,  stray_2 : vec2<f32>,  ahead_3 : f32) -> SwAhead_0
{
    var x_35 : SwAhead_0;
    x_35.place_7 = vec4<f32>(m_30.u_21, m_30.far_0 + length(m_30.w_25) * ahead_3 * 1.0010000467300415f + stray_2.y);
    x_35.v_39 = vec4<f32>(m_30.v_29, stray_2.x);
    return x_35;
}

fn sw_keep_ahead_0( k_134 : SwTile_0,  place_8 : u32,  x_36 : SwAhead_0)
{
    sw_keep_place_0(k_134, place_8, x_36.place_7);
    if(place_8 < u32(224))
    {
        g_sw_turn_0[place_8] = x_36.v_39;
    }
    else
    {
        sw_0[sw_beyond_at_0(k_134, place_8) + u32(1)] = x_36.v_39;
    }
    return;
}

fn sw_kept_0( place_9 : u32,  t_40 : f32) -> SwMotion_0
{
    var m_31 : SwMotion_0;
    m_31.u_21 = g_sw_place_0[place_9].xyz;
    m_31.far_0 = g_sw_place_0[place_9].w;
    m_31.q_53 = quat_of_0(g_sw_turn_0[place_9]);
    m_31.v_29 = g_sw_going_0[place_9].xyz;
    m_31.w_25 = vec3<f32>(g_sw_going_0[place_9].w, g_sw_spin_0[place_9]);
    m_31.t_26 = t_40;
    return m_31;
}

fn sw_end_place_0( k_135 : SwTile_0,  end_8 : u32) -> vec4<f32>
{
    var place_10 : u32 = (end_8 & (u32(65535)));
    var _S1574 : vec4<f32>;
    if(place_10 < u32(256))
    {
        _S1574 = g_sw_place_0[place_10];
    }
    else
    {
        _S1574 = sw_0[sw_beyond_at_0(k_135, place_10)];
    }
    return _S1574;
}

fn sw_end_ahead_0( k_136 : SwTile_0,  end_9 : u32,  ahead_4 : f32) -> SwAhead_0
{
    var place_11 : u32 = (end_9 & (u32(65535)));
    if(place_11 < (k_136.count_8))
    {
        return sw_ahead_1(sw_kept_0(place_11, 0.0f), g_sw_stray_0[place_11], ahead_4);
    }
    var x_37 : SwAhead_0;
    x_37.place_7 = sw_end_place_0(k_136, end_9);
    var _S1575 : vec4<f32>;
    if(place_11 < u32(224))
    {
        _S1575 = g_sw_turn_0[place_11];
    }
    else
    {
        _S1575 = sw_0[sw_beyond_at_0(k_136, place_11) + u32(1)];
    }
    x_37.v_39 = _S1575;
    return x_37;
}

fn sw_pair_of_0( x_38 : vec4<f32>,  y_11 : vec4<f32>) -> SwPair_0
{
    var p_39 : SwPair_0;
    p_39.lay_0 = x_38.xyz;
    p_39.room_3 = x_38.w;
    p_39.reach_1 = y_11.x;
    p_39.a_29 = (bitcast<u32>((y_11.y)));
    p_39.b_118 = (bitcast<u32>((y_11.z)));
    p_39.side_17 = ((bitcast<u32>((y_11.w))) & (u32(2147483647)));
    return p_39;
}

fn sw_stays_clear_0( p_40 : SwPair_0,  a_31 : SwAhead_0,  b_120 : SwAhead_0,  ahead_5 : f32) -> bool
{
    var way_4 : vec3<f32> = b_120.place_7.xyz - a_31.place_7.xyz - p_40.lay_0;
    return ((max(length(way_4), length(way_4 + (b_120.v_39.xyz - a_31.v_39.xyz) * vec3<f32>(ahead_5))) + (a_31.v_39.w + b_120.v_39.w) + (a_31.place_7.w + b_120.place_7.w) * p_40.reach_1) * 1.00010001659393311f + 0.00000999999974738f) < (p_40.room_3);
}

fn sw_heat_0( n_26 : u32,  points_2 : bool,  touched_2 : bool,  front_0 : u32,  last_2 : u32)
{
    var _S1576 : bool;
    if(points_2)
    {
        _S1576 = touched_2;
    }
    else
    {
        _S1576 = false;
    }
    if(_S1576)
    {
        var i_76 : u32 = atomicAdd(&(g_sw_hot_0[i32(1)]), u32(1));
        if(i_76 < u32(64))
        {
            g_sw_list_0[u32(128) + i_76] = n_26;
            return;
        }
    }
    var _S1577 : i32;
    if(points_2)
    {
        _S1577 = i32(2);
    }
    else
    {
        _S1577 = i32(0);
    }
    var i_77 : u32 = atomicAdd(&(g_sw_hot_0[_S1577]), u32(1));
    var _S1578 : u32;
    if(points_2)
    {
        _S1578 = u32(64);
    }
    else
    {
        _S1578 = u32(128);
    }
    if(i_77 < _S1578)
    {
        if(points_2)
        {
            _S1578 = u32(255) - i_77;
        }
        else
        {
            _S1578 = i_77;
        }
        g_sw_list_0[_S1578] = n_26;
    }
    else
    {
        if(points_2)
        {
            _S1578 = last_2 - i_77;
        }
        else
        {
            _S1578 = front_0 + i_77;
        }
        atomicStore(&(atom_0[a_sw_list_0(_S1578)]), n_26);
    }
    return;
}

fn sw_hots_0() -> SwHots_0
{
    var x_39 : SwHots_0;
    var _S1579 : u32 = atomicLoad(&(g_sw_hot_0[i32(0)]));
    x_39.meets_0 = _S1579;
    x_39.from_11 = ((_S1579 + u32(31)) & (u32(4294967264)));
    var _S1580 : u32 = atomicLoad(&(g_sw_hot_0[i32(1)]));
    x_39.touched_0 = min(_S1580, u32(64));
    var others_1 : u32 = atomicLoad(&(g_sw_hot_0[i32(2)]));
    var most_4 : u32 = x_39.from_11 + others_1;
    var _S1581 : u32;
    if((most_4 + u32(4) * x_39.touched_0) <= u32(192))
    {
        _S1581 = u32(4);
    }
    else
    {
        var _S1582 : i32;
        if((most_4 + u32(2) * x_39.touched_0) <= u32(192))
        {
            _S1582 = i32(2);
        }
        else
        {
            _S1582 = i32(1);
        }
        _S1581 = u32(_S1582);
    }
    x_39.ways_0 = _S1581;
    x_39.end_6 = most_4 + _S1581 * x_39.touched_0;
    return x_39;
}

fn sw_hot_pair_0( x_40 : SwHots_0,  n_27 : u32,  front_1 : u32,  last_3 : u32,  part_2 : ptr<function, u32>,  parts_3 : ptr<function, u32>) -> u32
{
    (*part_2) = u32(0);
    (*parts_3) = u32(1);
    var _S1583 : u32;
    if(n_27 < (x_40.from_11))
    {
        if(n_27 >= (x_40.meets_0))
        {
            _S1583 = u32(4294967295);
        }
        else
        {
            if(n_27 < u32(128))
            {
                _S1583 = g_sw_list_0[n_27];
            }
            else
            {
                var _S1584 : u32 = atomicLoad(&(atom_0[a_sw_list_0(front_1 + n_27)]));
                _S1583 = _S1584;
            }
        }
        return _S1583;
    }
    var i_78 : u32 = n_27 - x_40.from_11;
    var _S1585 : u32 = x_40.ways_0 * x_40.touched_0;
    if(i_78 < _S1585)
    {
        (*parts_3) = x_40.ways_0;
        var _S1586 : u32 = i_78 % x_40.ways_0;
        (*part_2) = _S1586;
        var _S1587 : u32 = i_78 / (*parts_3);
        return g_sw_list_0[u32(128) + _S1587];
    }
    var i_79 : u32 = i_78 - _S1585;
    if(i_79 < u32(64))
    {
        _S1583 = g_sw_list_0[u32(255) - i_79];
    }
    else
    {
        var _S1588 : u32 = atomicLoad(&(atom_0[a_sw_list_0(last_3 - i_79)]));
        _S1583 = _S1588;
    }
    return _S1583;
}

fn sw_hot_at_0( at_67 : u32,  part_3 : u32,  parts_4 : u32) -> SwHot_0
{
    var hot_0 : SwHot_0;
    hot_0.at_62 = at_67;
    hot_0.pair_0 = sw_pair_of_0(sw_0[at_67], sw_0[at_67 + u32(1)]);
    hot_0.points_0 = (((bitcast<u32>((sw_0[at_67 + u32(1)].w))) & (u32(2147483648)))) != u32(0);
    hot_0.fresh_0 = true;
    hot_0.ahead_1 = vec2<f32>(0.0f);
    hot_0.set_0 = u32(0);
    hot_0.part_0 = part_3;
    hot_0.parts_1 = parts_4;
    return hot_0;
}

fn sw_need_0( end_10 : u32,  far_3 : u32)
{
    var i_80 : u32 = ((end_10 & (u32(65535)))) - far_3;
    if(i_80 < u32(1024))
    {
        var _S1589 : u32 = atomicOr(&(g_sw_need_0[(i_80 >> (u32(5)))]), (u32(1) << (((i_80 & (u32(31)))))));
    }
    return;
}

fn sw_hot_ahead_0( k_137 : SwTile_0,  p_41 : SwPair_0,  ahead_6 : f32) -> vec2<f32>
{
    var a_32 : SwAhead_0 = sw_end_ahead_0(k_137, p_41.a_29, ahead_6);
    var b_121 : SwAhead_0 = sw_end_ahead_0(k_137, p_41.b_118, ahead_6);
    return vec2<f32>(length(b_121.v_39.xyz - a_32.v_39.xyz) * ahead_6 + (a_32.v_39.w + b_121.v_39.w), a_32.place_7.w + b_121.place_7.w);
}

fn sw_side_at_0( k_138 : SwTile_0,  e_26 : u32) -> u32
{
    return k_138.sides_4 + u32(13) * e_26;
}

fn sw_end_placed_0( end_11 : u32,  far_4 : u32) -> u32
{
    var place_12 : u32 = (end_11 & (u32(65535)));
    var _S1590 : u32;
    if(place_12 < far_4)
    {
        _S1590 = end_11;
    }
    else
    {
        var _S1591 : u32 = (end_11 & (u32(4294901760)));
        var _S1592 : u32 = sw_needed_before_0(place_12 - far_4);
        _S1590 = (_S1591 | ((far_4 + _S1592)));
    }
    return _S1590;
}

fn sw_struck_0( m_32 : u32,  dv_4 : ptr<function, vec3<f32>>,  dw_1 : ptr<function, vec3<f32>>)
{
    var a_33 : u32 = u32(6) * m_32;
    var _S1593 : u32 = atomicLoad(&(g_sw_acc_0[a_33]));
    var _S1594 : f32 = f32((bitcast<i32>((_S1593))));
    var _S1595 : u32 = atomicLoad(&(g_sw_acc_0[a_33 + u32(1)]));
    var _S1596 : f32 = f32((bitcast<i32>((_S1595))));
    var _S1597 : u32 = atomicLoad(&(g_sw_acc_0[a_33 + u32(2)]));
    (*dv_4) = vec3<f32>(_S1594, _S1596, f32((bitcast<i32>((_S1597))))) / vec3<f32>(4.194304e+06f);
    var _S1598 : u32 = atomicLoad(&(g_sw_acc_0[a_33 + u32(3)]));
    var _S1599 : f32 = f32((bitcast<i32>((_S1598))));
    var _S1600 : u32 = atomicLoad(&(g_sw_acc_0[a_33 + u32(4)]));
    var _S1601 : f32 = f32((bitcast<i32>((_S1600))));
    var _S1602 : u32 = atomicLoad(&(g_sw_acc_0[a_33 + u32(5)]));
    (*dw_1) = vec3<f32>(_S1599, _S1601, f32((bitcast<i32>((_S1602))))) / vec3<f32>(1.048576e+06f);
    return;
}

fn sw_striker_now_0( place_13 : u32) -> SwMotion_0
{
    var s_69 : SwMotion_0 = sw_kept_0(place_13, 0.0f);
    s_69.t_26 = s_69.far_0;
    s_69.far_0 = 0.0f;
    return s_69;
}

fn sw_carried_0( m_33 : SwMotion_0,  dv_5 : vec3<f32>,  dw_2 : vec3<f32>,  h_15 : f32) -> SwMotion_0
{
    var _S1603 : SwMotion_0 = m_33;
    var _S1604 : vec3<f32> = _S1603.v_29 + dv_5;
    _S1603.v_29 = _S1604;
    var _S1605 : vec3<f32> = _S1603.w_25 + dw_2;
    _S1603.w_25 = _S1605;
    var _S1606 : vec3<f32> = vec3<f32>(h_15);
    _S1603.u_21 = _S1603.u_21 + _S1604 * _S1606;
    _S1603.q_53 = normalized_0(quat_mul_0(sw_small_turn_0(_S1605 * _S1606), _S1603.q_53));
    _S1603.t_26 = _S1603.t_26 + h_15;
    return _S1603;
}

fn sw_pass_0( at_68 : u32,  m_34 : SwMotion_0,  before_7 : f32,  when_0 : f32)
{
    var _S1607 : bool;
    if(before_7 >= when_0)
    {
        _S1607 = true;
    }
    else
    {
        _S1607 = (m_34.t_26) < when_0;
    }
    if(_S1607)
    {
        return;
    }
    sw_0[at_68] = vec4<f32>(m_34.u_21, sw_0[at_68].w);
    sw_0[at_68 + u32(1)] = quat_vec_0(m_34.q_53);
    return;
}

struct SwStriker_0
{
     rest_3 : vec3<f32>,
     inv_mass_17 : f32,
     inv_inertia_3 : vec3<f32>,
     own_2 : Quat_0,
};

fn sw_striker_of_0( mover_3 : u32) -> SwStriker_0
{
    var at_69 : u32 = sw_mover_0(mover_3);
    var _S1608 : vec4<f32> = load_fixed_0(at_69);
    var _S1609 : vec4<f32> = load_fixed_0(at_69 + u32(1));
    var _S1610 : vec4<f32> = load_fixed_0(at_69 + u32(2));
    var s_70 : SwStriker_0;
    s_70.rest_3 = _S1608.xyz;
    s_70.inv_mass_17 = _S1608.w;
    s_70.inv_inertia_3 = _S1609.xyz;
    s_70.own_2 = quat_of_0(_S1610);
    return s_70;
}

struct SwShape_0
{
     shape_3 : u32,
     mover_4 : u32,
     mu_0 : f32,
     s0_6 : vec4<f32>,
     s1_6 : vec4<f32>,
     s2_2 : vec4<f32>,
     modulus_4 : f32,
     striker_0 : SwStriker_0,
};

fn sw_shape_of_0( shape_4 : u32) -> SwShape_0
{
    var at_70 : u32 = sw_shape_0(shape_4);
    var _S1611 : vec4<f32> = load_fixed_0(at_70 + u32(3));
    var s_71 : SwShape_0;
    s_71.shape_3 = shape_4;
    s_71.mover_4 = (bitcast<u32>((_S1611.x)));
    var _S1612 : u32 = atomicLoad(&(atom_0[a_sw_mu_0() + shape_4]));
    s_71.mu_0 = (bitcast<f32>((_S1612)));
    s_71.s0_6 = load_fixed_0(at_70);
    s_71.s1_6 = load_fixed_0(at_70 + u32(1));
    s_71.s2_2 = load_fixed_0(at_70 + u32(2));
    s_71.modulus_4 = _S1611.y;
    s_71.striker_0 = sw_striker_of_0(s_71.mover_4);
    return s_71;
}

fn sw_turn_less_0( q_58 : Quat_0,  v_40 : vec3<f32>) -> vec3<f32>
{
    var u_25 : vec3<f32> = vec3<f32>(q_58.x_0, q_58.y_0, q_58.z_0);
    var t_41 : vec3<f32> = vec3<f32>(2.0f) * cross(u_25, v_40);
    return vec3<f32>(q_58.w_0) * t_41 + cross(u_25, t_41);
}

fn sw_turn_0( q_59 : Quat_0,  v_41 : vec3<f32>) -> vec3<f32>
{
    return v_41 + sw_turn_less_0(q_59, v_41);
}

fn sw_face_0( q_60 : Quat_0,  half_9 : vec3<f32>,  n_28 : vec3<f32>) -> vec2<f32>
{
    var l_16 : vec3<f32> = abs(rotate_0(conj_0(q_60), n_28));
    return vec2<f32>(dot(l_16, half_9), 4.0f * dot(l_16, half_9.yzx * half_9.zxy));
}

fn sw_sample_0( half_10 : vec3<f32>,  i_81 : u32) -> vec3<f32>
{
    var s_72 : f32 = select(1.0f, -1.0f, ((i_81 & (u32(1)))) == u32(0));
    var axis_8 : u32 = (i_81 - u32(8)) / u32(2);
    return select(vec3<f32>(select(0.0f, s_72 * half_10.x, axis_8 == u32(0)), select(0.0f, s_72 * half_10.y, axis_8 == u32(1)), select(0.0f, s_72 * half_10.z, axis_8 == u32(2))), vec3<f32>(0.89999997615814209f) * half_10 * vec3<f32>(s_72, select(1.0f, -1.0f, ((i_81 & (u32(2)))) == u32(0)), select(1.0f, -1.0f, ((i_81 & (u32(4)))) == u32(0))), i_81 < u32(8));
}

fn sw_spin_0( own_3 : Quat_0,  inv_inertia_4 : vec3<f32>,  q_61 : Quat_0,  x_41 : vec3<f32>) -> vec3<f32>
{
    var r_47 : Quat_0 = quat_mul_0(q_61, own_3);
    return rotate_0(r_47, inv_inertia_4 * rotate_0(conj_0(r_47), x_41));
}

fn sw_swing_0( w2_0 : f32) -> f32
{
    var half_11 : f32 = 0.5f * sqrt(abs(w2_0));
    var _S1613 : bool = w2_0 >= 0.0f;
    var q_62 : f32;
    if(_S1613)
    {
        q_62 = sin(half_11);
    }
    else
    {
        q_62 = 0.5f * (exp(half_11) - exp(- half_11));
    }
    var _S1614 : f32;
    if(_S1613)
    {
        _S1614 = 4.0f;
    }
    else
    {
        _S1614 = -4.0f;
    }
    return _S1614 * q_62 * q_62;
}

fn sw_spring_0( k_139 : f32,  c_43 : f32,  x_42 : f32,  v_42 : f32,  light_0 : f32,  h_16 : f32) -> f32
{
    var s_73 : f32 = 0.5f * c_43 * light_0 * h_16;
    var e_27 : f32 = exp(- s_73);
    var w2_1 : f32 = k_139 * light_0 * h_16 * h_16 - s_73 * s_73;
    var _S1615 : f32 = w2_1 * (1.0f - w2_1 * 0.0833333358168602f * (1.0f - w2_1 * 0.03333333507180214f * (1.0f - w2_1 * 0.01785714365541935f * (1.0f - w2_1 * 0.01111111138015985f))));
    var swing_0 : f32;
    if((abs(w2_1)) > 2.0f)
    {
        swing_0 = sw_swing_0(w2_1);
    }
    else
    {
        swing_0 = _S1615;
    }
    var _S1616 : f32 = 1.0f - e_27;
    return max(((_S1616 * _S1616 + e_27 * swing_0) / h_16 * x_42 + (1.0f - e_27 * e_27) * v_42) / (light_0 * h_16), 0.0f);
}

fn sw_shove_here_0( k_140 : f32,  c_44 : f32,  deep_0 : f32,  rate_0 : vec3<f32>,  n_29 : vec3<f32>,  split_0 : f32,  most_5 : f32,  mu_1 : f32,  h_17 : f32) -> vec3<f32>
{
    var vn_0 : f32 = dot(rate_0, n_29);
    var push_0 : f32 = sw_spring_0(k_140, c_44, deep_0, - vn_0, split_0, h_17);
    var slide_0 : vec3<f32> = rate_0 - n_29 * vec3<f32>(vn_0);
    var speed_20 : f32 = length(slide_0);
    var _S1617 : f32 = mu_1 * push_0;
    var _S1618 : f32 = min(_S1617, min(most_5, _S1617 / 0.00100000004749745f) * speed_20);
    var _S1619 : vec3<f32> = n_29 * vec3<f32>(push_0);
    var _S1620 : vec3<f32>;
    if(speed_20 > 0.0f)
    {
        _S1620 = slide_0 * vec3<f32>((_S1618 / speed_20));
    }
    else
    {
        _S1620 = vec3<f32>(0.0f);
    }
    return _S1619 - _S1620;
}

fn sw_shove_0( k_141 : f32,  c_45 : f32,  deep_1 : f32,  rate_1 : vec3<f32>,  n_30 : vec3<f32>,  split_1 : f32,  most_6 : f32,  mu_2 : f32,  h_18 : f32) -> vec3<f32>
{
    return sw_shove_here_0(k_141, c_45, deep_1, rate_1, n_30, split_1, most_6, mu_2, h_18);
}

fn sw_press_box_0( piece_0 : SwPiece_0,  m_35 : SwMotion_0,  striker_1 : SwStriker_0,  s_74 : SwMotion_0,  qp_0 : Quat_0,  qk_0 : Quat_0,  hk_0 : vec3<f32>,  modulus_5 : f32,  r_48 : vec3<f32>,  off_5 : vec3<f32>,  arm0_0 : vec3<f32>,  mu_3 : f32,  h_19 : f32,  slack_0 : f32,  force_6 : ptr<function, vec3<f32>>,  couple_p_0 : ptr<function, vec3<f32>>,  couple_m_0 : ptr<function, vec3<f32>>,  depth_8 : ptr<function, f32>) -> bool
{
    var _S1621 : vec3<f32> = vec3<f32>(0.0f);
    (*force_6) = _S1621;
    (*couple_p_0) = _S1621;
    (*couple_m_0) = _S1621;
    (*depth_8) = 0.0f;
    var reach_3 : f32 = length(piece_0.half_8) + length(hk_0);
    if((dot(r_48, r_48)) >= (reach_3 * reach_3))
    {
        return false;
    }
    var line_0 : vec3<f32> = r_48 / vec3<f32>(max(length(r_48), 9.99999971718068537e-10f));
    var fp_0 : vec2<f32> = sw_face_0(qp_0, piece_0.half_8, line_0);
    var fk_0 : vec2<f32> = sw_face_0(qk_0, hk_0, line_0);
    var _S1622 : f32 = min(fp_0.y, fk_0.y) / (fp_0.x / piece_0.modulus_3 + fk_0.x / modulus_5);
    var n_31 : u32 = u32(0);
    var inside_0 : u32 = u32(0);
    var engaged_0 : u32 = u32(0);
    loop
    {
        if(n_31 < u32(56))
        {
        }
        else
        {
            break;
        }
        var i_82 : u32 = n_31 % u32(28);
        var _S1623 : bool;
        if(n_31 >= u32(28))
        {
            _S1623 = ((((inside_0 >> (i_82))) & (u32(1)))) == u32(0);
        }
        else
        {
            _S1623 = false;
        }
        if(_S1623)
        {
            n_31 = n_31 + u32(1);
            continue;
        }
        var of_p_0 : bool = i_82 < u32(14);
        var p_42 : vec3<f32>;
        if(of_p_0)
        {
            p_42 = rotate_0(qp_0, sw_sample_0(piece_0.half_8, i_82));
        }
        else
        {
            p_42 = r_48 + rotate_0(qk_0, sw_sample_0(hk_0, i_82 - u32(14)));
        }
        var box_5 : Quat_0;
        if(of_p_0)
        {
            box_5 = qk_0;
        }
        else
        {
            box_5 = qp_0;
        }
        var _S1624 : Quat_0 = conj_0(box_5);
        var _S1625 : vec3<f32>;
        if(of_p_0)
        {
            _S1625 = p_42 - r_48;
        }
        else
        {
            _S1625 = p_42;
        }
        var l_17 : vec3<f32> = rotate_0(_S1624, _S1625);
        var _S1626 : vec3<f32>;
        if(of_p_0)
        {
            _S1626 = hk_0;
        }
        else
        {
            _S1626 = piece_0.half_8;
        }
        var room_5 : vec3<f32> = _S1626 - abs(l_17);
        var _S1627 : f32 = room_5.x;
        var _S1628 : f32 = room_5.y;
        var _S1629 : f32 = min(_S1627, min(_S1628, room_5.z));
        if(_S1629 <= 0.0f)
        {
            n_31 = n_31 + u32(1);
            continue;
        }
        (*depth_8) = max((*depth_8), _S1629);
        if(_S1629 <= slack_0)
        {
            n_31 = n_31 + u32(1);
            continue;
        }
        if(n_31 < u32(28))
        {
            var _S1630 : u32 = engaged_0 + u32(1);
            inside_0 = (inside_0 | (((u32(1) << (i_82)))));
            engaged_0 = _S1630;
            n_31 = n_31 + u32(1);
            continue;
        }
        var _S1631 : i32;
        if(_S1627 <= _S1629)
        {
            _S1631 = i32(0);
        }
        else
        {
            if(_S1628 <= _S1629)
            {
                _S1631 = i32(1);
            }
            else
            {
                _S1631 = i32(2);
            }
        }
        var axis_9 : u32 = u32(_S1631);
        var _S1632 : f32;
        if(axis_9 == u32(0))
        {
            _S1632 = f32((i32(sign((l_17.x)))));
        }
        else
        {
            _S1632 = 0.0f;
        }
        var _S1633 : f32;
        if(axis_9 == u32(1))
        {
            _S1633 = f32((i32(sign((l_17.y)))));
        }
        else
        {
            _S1633 = 0.0f;
        }
        var _S1634 : f32;
        if(axis_9 == u32(2))
        {
            _S1634 = f32((i32(sign((l_17.z)))));
        }
        else
        {
            _S1634 = 0.0f;
        }
        var _S1635 : vec3<f32> = rotate_0(box_5, vec3<f32>(_S1632, _S1633, _S1634));
        var _S1636 : f32;
        if(of_p_0)
        {
            _S1636 = 1.0f;
        }
        else
        {
            _S1636 = -1.0f;
        }
        var normal_0 : vec3<f32> = _S1635 * vec3<f32>(_S1636);
        var at_p_0 : vec3<f32> = off_5 + p_42;
        var at_m_0 : vec3<f32> = arm0_0 + p_42 - r_48;
        var c1_8 : vec3<f32> = rotate_0(conj_0(qp_0), cross(at_p_0, normal_0));
        var c2_9 : vec3<f32> = cross(at_m_0, normal_0);
        var light_1 : f32 = piece_0.inv_mass_16 + striker_1.inv_mass_17 + dot(c1_8 * piece_0.inv_inertia_2, c1_8) + dot(c2_9, sw_spin_0(striker_1.own_2, striker_1.inv_inertia_3, s_74.q_53, c2_9));
        var _S1637 : f32 = f32(engaged_0);
        var k_142 : f32 = _S1622 / max(_S1637, 10.0f);
        var split_2 : f32 = _S1637 * light_1;
        var f_27 : vec3<f32> = sw_shove_0(k_142, 2.0f * params_0.sw_loose_0 * sqrt(k_142 / light_1), _S1629 - slack_0, m_35.v_29 + cross(m_35.w_25, at_p_0) - (s_74.v_29 + cross(s_74.w_25, at_m_0)), normal_0, split_2, 0.40000000596046448f / (h_19 * split_2), mu_3, h_19);
        (*force_6) = (*force_6) + f_27;
        (*couple_p_0) = (*couple_p_0) + cross(at_p_0, f_27);
        (*couple_m_0) = (*couple_m_0) + cross(at_m_0, f_27);
        n_31 = n_31 + u32(1);
    }
    return inside_0 != u32(0);
}

fn sw_press_0( piece_1 : SwPiece_0,  m_36 : SwMotion_0,  x_43 : SwShape_0,  s_75 : SwMotion_0,  h_20 : f32,  slack_1 : f32,  force_7 : ptr<function, vec3<f32>>,  couple_p_1 : ptr<function, vec3<f32>>,  couple_m_1 : ptr<function, vec3<f32>>,  depth_9 : ptr<function, f32>) -> bool
{
    (*depth_9) = 0.0f;
    var _S1638 : vec3<f32> = vec3<f32>(0.0f);
    (*force_7) = _S1638;
    (*couple_p_1) = _S1638;
    (*couple_m_1) = _S1638;
    var kind_0 : u32 = (bitcast<u32>((x_43.s2_2.w)));
    var _S1639 : bool;
    if(kind_0 != u32(0))
    {
        _S1639 = kind_0 != u32(2);
    }
    else
    {
        _S1639 = false;
    }
    if(_S1639)
    {
        return false;
    }
    var radius_6 : f32;
    if(kind_0 == u32(0))
    {
        radius_6 = x_43.s0_6.w;
    }
    else
    {
        radius_6 = length(x_43.s2_2.xyz);
    }
    var _S1640 : vec3<f32> = x_43.s0_6.xyz;
    var r_49 : vec3<f32> = x_43.striker_0.rest_3 - piece_1.rest_1 + (s_75.u_21 - m_36.u_21);
    if((length(r_49)) > (radius_6 + length(piece_1.half_8) + length(_S1640) + length(piece_1.centre_7) + 2.0f * h_20 * (length(s_75.v_29) + length(m_36.v_29)) + 0.00100000004749745f))
    {
        return false;
    }
    var arm0_1 : vec3<f32> = sw_turn_0(s_75.q_53, rotate_0(x_43.striker_0.own_2, _S1640));
    var off_6 : vec3<f32> = sw_turn_0(m_36.q_53, piece_1.centre_7);
    var r_50 : vec3<f32> = r_49 + arm0_1 - off_6;
    var box_6 : Quat_0 = quat_mul_0(m_36.q_53, piece_1.box_4);
    if(kind_0 == u32(2))
    {
        var _S1641 : bool = sw_press_box_0(piece_1, m_36, x_43.striker_0, s_75, box_6, quat_mul_0(s_75.q_53, quat_mul_0(x_43.striker_0.own_2, quat_of_0(x_43.s1_6))), x_43.s2_2.xyz, x_43.modulus_4, r_50, off_6, arm0_1, x_43.mu_0, h_20, slack_1, &((*force_7)), &((*couple_p_1)), &((*couple_m_1)), &((*depth_9)));
        return _S1641;
    }
    var _S1642 : Quat_0 = conj_0(box_6);
    var l_18 : vec3<f32> = rotate_0(_S1642, r_50);
    var c_46 : vec3<f32> = clamp(l_18, (vec3<f32>(0) - piece_1.half_8), piece_1.half_8);
    var o_22 : vec3<f32> = l_18 - c_46;
    var dist_1 : f32 = length(o_22);
    var dir_3 : vec3<f32>;
    var c_47 : vec3<f32>;
    if(dist_1 > 9.99999971718068537e-10f)
    {
        if(dist_1 >= radius_6)
        {
            return false;
        }
        dir_3 = o_22 / vec3<f32>(dist_1);
        (*depth_9) = radius_6 - dist_1;
        c_47 = c_46;
    }
    else
    {
        var in_0 : vec3<f32> = piece_1.half_8 - abs(l_18);
        var _S1643 : f32 = in_0.x;
        var _S1644 : f32 = in_0.y;
        if(_S1643 <= _S1644)
        {
            _S1639 = _S1643 <= (in_0.z);
        }
        else
        {
            _S1639 = false;
        }
        var _S1645 : i32;
        if(_S1639)
        {
            _S1645 = i32(0);
        }
        else
        {
            if(_S1644 <= (in_0.z))
            {
                _S1645 = i32(1);
            }
            else
            {
                _S1645 = i32(2);
            }
        }
        var f_28 : u32 = u32(_S1645);
        dir_3 = _S1638;
        var _S1646 : f32;
        if((l_18[f_28]) < 0.0f)
        {
            _S1646 = -1.0f;
        }
        else
        {
            _S1646 = 1.0f;
        }
        dir_3[f_28] = _S1646;
        (*depth_9) = radius_6 + in_0[f_28];
        c_47 = l_18;
    }
    var line_1 : vec3<f32> = abs(l_18) / vec3<f32>(max(length(l_18), 9.99999971718068537e-10f));
    var ds_0 : vec3<f32> = abs(r_50) / vec3<f32>(max(length(r_50), 9.99999971718068537e-10f));
    var sum_7 : f32 = ds_0.x + ds_0.y + ds_0.z;
    var kc_0 : f32 = min(4.0f * dot(line_1, piece_1.half_8.yzx * piece_1.half_8.zxy), 4.0f * radius_6 * radius_6 * sum_7) / (dot(line_1, piece_1.half_8) / piece_1.modulus_3 + sum_7 * radius_6 / x_43.modulus_4);
    var normal_1 : vec3<f32> = (vec3<f32>(0) - rotate_0(box_6, dir_3));
    var point_3 : vec3<f32> = rotate_0(box_6, c_47);
    var at_p_1 : vec3<f32> = off_6 + point_3;
    var at_m_1 : vec3<f32> = arm0_1 + (point_3 - r_50);
    var light0_0 : f32 = piece_1.inv_mass_16 + x_43.striker_0.inv_mass_17;
    var m_red_0 : f32 = 1.0f / light0_0;
    var c1_9 : vec3<f32> = rotate_0(_S1642, cross(at_p_1, normal_1));
    var c2_10 : vec3<f32> = cross(at_m_1, normal_1);
    var light_2 : f32 = light0_0 + dot(c1_9 * piece_1.inv_inertia_2, c1_9) + dot(c2_10, sw_spin_0(x_43.striker_0.own_2, x_43.striker_0.inv_inertia_3, s_75.q_53, c2_10));
    var rate_2 : vec3<f32> = m_36.v_29 + cross(m_36.w_25, at_p_1) - (s_75.v_29 + cross(s_75.w_25, at_m_1));
    var damp_0 : f32 = 2.0f * params_0.sw_loose_0 * sqrt(kc_0 * m_red_0);
    if((*depth_9) <= slack_1)
    {
        return false;
    }
    var _S1647 : vec3<f32> = sw_shove_0(kc_0, damp_0, (*depth_9) - slack_1, rate_2, normal_1, light_2, 0.25f * m_red_0 / h_20, x_43.mu_0, h_20);
    (*force_7) = _S1647;
    (*couple_p_1) = cross(at_p_1, _S1647);
    (*couple_m_1) = cross(at_m_1, (*force_7));
    return true;
}

fn sw_react_0( a_34 : u32,  x_44 : vec3<f32>,  scale_16 : f32)
{
    var i_83 : u32 = u32(0);
    loop
    {
        if(i_83 < u32(3))
        {
        }
        else
        {
            break;
        }
        var _S1648 : u32 = atomicAdd(&(g_sw_acc_0[a_34 + i_83]), (bitcast<u32>((i32(round(clamp(x_44[i_83] * scale_16, -2.0e+09f, 2.0e+09f)))))));
        i_83 = i_83 + u32(1);
    }
    return;
}

fn sw_joint_keep_0( o_23 : u32,  hist_0 : vec4<f32>,  slip_0 : vec4<f32>)
{
    sw_0[o_23 + u32(9)] = hist_0;
    sw_0[o_23 + u32(10)] = slip_0;
    return;
}

struct SwJoint_0
{
     r0_1 : vec4<f32>,
     r1_3 : vec4<f32>,
     r2_3 : vec4<f32>,
     r3_1 : vec4<f32>,
     k0_0 : vec4<f32>,
     k1_0 : vec4<f32>,
     k2_0 : vec4<f32>,
     strength_1 : vec4<f32>,
     energy_7 : vec4<f32>,
     hist_1 : vec4<f32>,
     slip_1 : vec4<f32>,
};

fn sw_joint_with_0( o_24 : u32,  hist_2 : vec4<f32>,  slip_2 : vec4<f32>) -> SwJoint_0
{
    var j_55 : SwJoint_0;
    j_55.r0_1 = load_fixed_0(o_24);
    j_55.r1_3 = load_fixed_0(o_24 + u32(1));
    j_55.r2_3 = load_fixed_0(o_24 + u32(2));
    j_55.r3_1 = load_fixed_0(o_24 + u32(3));
    j_55.k0_0 = load_fixed_0(o_24 + u32(4));
    j_55.k1_0 = load_fixed_0(o_24 + u32(5));
    j_55.k2_0 = load_fixed_0(o_24 + u32(6));
    j_55.strength_1 = load_fixed_0(o_24 + u32(7));
    j_55.energy_7 = load_fixed_0(o_24 + u32(8));
    j_55.hist_1 = hist_2;
    j_55.slip_1 = slip_2;
    return j_55;
}

fn sw_end_now_0( k_143 : SwTile_0,  end_12 : u32) -> SwMotion_0
{
    var place_14 : u32 = (end_12 & (u32(65535)));
    if(place_14 < u32(224))
    {
        return sw_kept_0(place_14, k_143.t_37);
    }
    var at_71 : u32 = sw_beyond_at_0(k_143, place_14);
    var u_26 : vec4<f32> = sw_end_place_0(k_143, end_12);
    var m_37 : SwMotion_0;
    m_37.u_21 = u_26.xyz;
    m_37.far_0 = u_26.w;
    m_37.q_53 = quat_of_0(sw_0[at_71 + u32(1)]);
    m_37.v_29 = sw_0[at_71 + u32(2)].xyz;
    m_37.w_25 = sw_0[at_71 + u32(3)].xyz;
    m_37.t_26 = k_143.t_37;
    return m_37;
}

fn sw_patch_0( k_144 : f32,  g1_0 : f32,  g2_0 : f32,  open_0 : f32,  a_35 : vec2<f32>) -> vec3<f32>
{
    var _S1649 : vec3<f32> = vec3<f32>(0.0f);
    var i_84 : u32 = u32(0);
    var p_43 : vec3<f32> = _S1649;
    loop
    {
        if(i_84 < u32(4))
        {
        }
        else
        {
            break;
        }
        var s1_7 : f32;
        if(((i_84 & (u32(1)))) == u32(0))
        {
            s1_7 = - g1_0;
        }
        else
        {
            s1_7 = g1_0;
        }
        var s2_3 : f32;
        if(((i_84 & (u32(2)))) == u32(0))
        {
            s2_3 = - g2_0;
        }
        else
        {
            s2_3 = g2_0;
        }
        var o_25 : f32 = open_0 + a_35.x * s2_3 - a_35.y * s1_7;
        if(o_25 < 0.0f)
        {
            p_43 = p_43 + vec3<f32>((k_144 * o_25)) * vec3<f32>(1.0f, s2_3, - s1_7);
        }
        i_84 = i_84 + u32(1);
    }
    return p_43;
}

fn sw_damage_0( ductile_0 : bool,  k_145 : f32,  r_51 : f32) -> f32
{
    if(k_145 <= 1.0f)
    {
        return 0.0f;
    }
    if(ductile_0)
    {
        var _S1650 : f32;
        if(k_145 >= (0.5f * (r_51 + 1.0f)))
        {
            _S1650 = 1.0f;
        }
        else
        {
            _S1650 = 1.0f - 1.0f / k_145;
        }
        return _S1650;
    }
    if(r_51 <= 1.0f)
    {
        return 1.0f;
    }
    return min(r_51 * (k_145 - 1.0f) / (k_145 * (r_51 - 1.0f)), 1.0f);
}

fn sw_pull_0( j_56 : ptr<function, SwJoint_0>,  ma_1 : SwMotion_0,  mb_2 : SwMotion_0,  h_21 : f32,  force_8 : ptr<function, vec3<f32>>,  couple_0 : ptr<function, vec3<f32>>,  from_a_0 : ptr<function, vec3<f32>>,  from_b_0 : ptr<function, vec3<f32>>)
{
    var r1_4 : vec4<f32> = (*j_56).r1_3;
    var hist_3 : vec4<f32> = (*j_56).hist_1;
    var slip_3 : vec4<f32> = (*j_56).slip_1;
    var ductile_1 : bool = (((bitcast<u32>(((*j_56).r0_1.w))) & (u32(1073741824)))) != u32(0);
    var ks_2 : f32 = (*j_56).k0_0.x;
    var kn_2 : f32 = (*j_56).k0_0.y;
    var kt_5 : f32 = (*j_56).k1_0.x;
    var area_3 : f32 = (*j_56).k1_0.y;
    var torsion_0 : f32 = (*j_56).k1_0.z;
    var friction_0 : f32 = (*j_56).k1_0.w;
    var kb_10 : vec2<f32> = (*j_56).k0_0.zw;
    var width_0 : vec2<f32> = (*j_56).k2_0.xy;
    var section_0 : vec2<f32> = (*j_56).k2_0.zw;
    var m_red_1 : f32 = (*j_56).r2_3.w;
    var q_63 : Quat_0 = normalized_0(quat_of_0(quat_vec_0(ma_1.q_53) + quat_vec_0(mb_2.q_53)));
    var _S1651 : vec3<f32> = (*j_56).r2_3.xyz;
    var e0_1 : vec3<f32> = sw_turn_0(q_63, _S1651);
    var _S1652 : vec3<f32> = (*j_56).r3_1.xyz;
    var e1_2 : vec3<f32> = sw_turn_0(q_63, cross(_S1652, _S1651));
    var e2_2 : vec3<f32> = sw_turn_0(q_63, _S1652);
    var _S1653 : vec3<f32> = (*j_56).r0_1.xyz;
    var la_0 : vec3<f32> = sw_turn_less_0(ma_1.q_53, _S1653);
    var _S1654 : vec3<f32> = (*j_56).r1_3.xyz;
    var lb_0 : vec3<f32> = sw_turn_less_0(mb_2.q_53, _S1654);
    var gap_2 : vec3<f32> = mb_2.u_21 + lb_0 - (ma_1.u_21 + la_0);
    var rel_7 : Quat_0 = quat_mul_0(mb_2.q_53, conj_0(ma_1.q_53));
    var _S1655 : vec3<f32> = vec3<f32>(rel_7.x_0, rel_7.y_0, rel_7.z_0);
    var share_3 : f32;
    if((rel_7.w_0) < 0.0f)
    {
        share_3 = -2.0f;
    }
    else
    {
        share_3 = 2.0f;
    }
    var phi_6 : vec3<f32> = _S1655 * vec3<f32>(share_3);
    var _S1656 : f32 = dot(e0_1, gap_2);
    var _S1657 : f32 = dot(e1_2, gap_2);
    var _S1658 : f32 = dot(e2_2, gap_2);
    var d_45 : vec3<f32> = vec3<f32>(_S1656, _S1657, _S1658);
    var _S1659 : f32 = dot(e0_1, phi_6);
    var _S1660 : f32 = dot(e1_2, phi_6);
    var _S1661 : f32 = dot(e2_2, phi_6);
    var a_36 : vec3<f32> = vec3<f32>(_S1659, _S1660, _S1661);
    var _S1662 : vec3<f32> = vec3<f32>(0.5f) * gap_2;
    (*from_a_0) = _S1653 + la_0 + _S1662;
    var _S1663 : vec3<f32> = _S1654 + lb_0 - _S1662;
    (*from_b_0) = _S1663;
    var rate_3 : vec3<f32> = mb_2.v_29 + cross(mb_2.w_25, _S1663) - (ma_1.v_29 + cross(ma_1.w_25, (*from_a_0)));
    var spin_3 : vec3<f32> = mb_2.w_25 - ma_1.w_25;
    var _S1664 : f32 = dot(e0_1, rate_3);
    var _S1665 : f32 = dot(e1_2, rate_3);
    var _S1666 : f32 = dot(e2_2, rate_3);
    var dr_2 : vec3<f32> = vec3<f32>(_S1664, _S1665, _S1666);
    var _S1667 : f32 = dot(e0_1, spin_3);
    var _S1668 : f32 = dot(e1_2, spin_3);
    var ar_0 : vec3<f32> = vec3<f32>(_S1667, _S1668, dot(e2_2, spin_3));
    var intact_7 : bool = (hist_3.x) < 1.0f;
    if(intact_7)
    {
        share_3 = 1.0f;
    }
    else
    {
        share_3 = clamp(max(1.0f - abs(_S1656) / width_0.x, 0.0f) * max(1.0f - abs(_S1657) / width_0.y, 0.0f), 0.0f, 1.0f);
    }
    var _S1669 : f32 = width_0.x;
    var g1_1 : f32 = 0.28867512941360474f * _S1669;
    var _S1670 : f32 = width_0.y;
    var g2_1 : f32 = 0.28867512941360474f * _S1670;
    var _S1671 : bool = !intact_7;
    if(_S1671)
    {
        slip_3[i32(3)] = min(slip_3.w, max(abs(_S1659) * g2_1 + abs(_S1660) * g1_1 - _S1658, 0.0f));
    }
    var ft_2 : f32;
    var p_44 : vec3<f32>;
    if(intact_7)
    {
        var strength_2 : vec4<f32> = (*j_56).strength_1;
        var energy_8 : vec4<f32> = (*j_56).energy_7;
        var n_32 : f32 = kn_2 * _S1658;
        var _S1672 : vec2<f32> = vec2<f32>(_S1659, _S1660);
        var m_38 : vec2<f32> = kb_10 * _S1672;
        var axial_1 : f32 = n_32 / area_3;
        var _S1673 : f32 = section_0.x;
        var _S1674 : f32 = section_0.y;
        var _S1675 : vec2<f32> = vec2<f32>(_S1656, _S1657);
        var _S1676 : f32 = kt_5 * _S1661;
        var tension_3 : f32 = (axial_1 + (abs(m_38.x) / _S1673 + abs(m_38.y) / _S1674)) / (*j_56).strength_1.x;
        var _S1677 : f32 = - axial_1;
        var shear_2 : f32 = (ks_2 * length(_S1675) / area_3 + abs(_S1676) / torsion_0) / min((*j_56).strength_1.z + friction_0 * max(_S1677, 0.0f), (*j_56).strength_1.w);
        var _S1678 : f32 = max(tension_3, shear_2);
        if((hist_3.x) > 0.0f)
        {
            p_44 = sw_patch_0(0.25f * kn_2 * (1.0f - hist_3.y), g1_1, g2_1, _S1658, _S1672);
        }
        else
        {
            p_44 = vec3<f32>(0.0f);
        }
        if(_S1678 > (hist_3.z))
        {
            if(_S1678 > 1.0f)
            {
                var _S1679 : f32 = ks_2 * dot(_S1675, _S1675) + dot(kb_10, _S1672 * _S1672) + _S1676 * _S1661;
                if(_S1658 > 0.0f)
                {
                    ft_2 = n_32 * _S1658;
                }
                else
                {
                    ft_2 = 0.0f;
                }
                var psi_0 : f32 = 0.5f * (_S1679 + ft_2);
                if(psi_0 > 0.0f)
                {
                    if(tension_3 >= shear_2)
                    {
                        ft_2 = energy_8.x;
                    }
                    else
                    {
                        ft_2 = energy_8.y;
                    }
                    hist_3[i32(0)] = max(sw_damage_0(ductile_1, _S1678, ft_2 * area_3 * _S1678 * _S1678 / psi_0), hist_3.x);
                }
            }
            hist_3[i32(2)] = _S1678;
        }
        if(n_32 < 0.0f)
        {
            var c_48 : vec2<f32> = m_38 * vec2<f32>((1.0f - hist_3.x)) + p_44.yz * vec2<f32>(hist_3.x);
            var press_0 : f32 = (_S1677 + abs(c_48.x) / _S1673 + abs(c_48.y) / _S1674) / strength_2.y;
            var buckle_0 : f32 = - n_32 / energy_8.w;
            var _S1680 : f32 = max(press_0, buckle_0);
            if(_S1680 > (hist_3.w))
            {
                if(_S1680 > 1.0f)
                {
                    var psi_1 : f32 = 0.5f * kn_2 * _S1658 * _S1658;
                    var _S1681 : bool;
                    if(ductile_1)
                    {
                        _S1681 = true;
                    }
                    else
                    {
                        _S1681 = buckle_0 > press_0;
                    }
                    hist_3[i32(1)] = max(sw_damage_0(_S1681, _S1680, energy_8.z * area_3 * _S1680 * _S1680 / psi_1), hist_3.y);
                    if((hist_3.y) >= 1.0f)
                    {
                        hist_3[i32(0)] = 1.0f;
                    }
                }
                hist_3[i32(3)] = _S1680;
            }
        }
        if((hist_3.x) >= 1.0f)
        {
            slip_3[i32(3)] = hist_3.y * max(- _S1658, 0.0f);
            hist_3[i32(1)] = 0.0f;
        }
    }
    var _S1682 : vec3<f32> = vec3<f32>(0.0f);
    var f_29 : vec3<f32> = _S1682;
    var c_49 : vec3<f32> = _S1682;
    var keep_0 : f32 = 1.0f - hist_3.x;
    if(keep_0 > 0.0f)
    {
        var beta_0 : f32 = r1_4.w;
        if(_S1658 > 0.0f)
        {
            ft_2 = kn_2;
        }
        else
        {
            ft_2 = kn_2 * (1.0f - hist_3.y);
        }
        var _S1683 : vec3<f32> = vec3<f32>(keep_0);
        var _S1684 : vec3<f32> = vec3<f32>(beta_0);
        f_29 = _S1683 * vec3<f32>(ks_2, ks_2, ft_2) * (d_45 + _S1684 * dr_2);
        c_49 = _S1683 * vec3<f32>(kb_10, kt_5) * (a_36 + _S1684 * ar_0);
    }
    if((hist_3.x) > 0.0f)
    {
        var g_3 : f32 = hist_3.x;
        var quarter_0 : f32 = 0.25f * kn_2 * (1.0f - hist_3.y) * share_3;
        var open_1 : f32 = _S1658 + slip_3.w;
        if(intact_7)
        {
            p_44 = sw_patch_0(quarter_0, g1_1, g2_1, open_1, vec2<f32>(_S1659, _S1660));
        }
        else
        {
            var stiff_0 : f32 = quarter_0 * h_21 + 0.5f * params_0.sw_loose_0 * sqrt(4.0f * quarter_0 * m_red_1);
            var _S1685 : f32 = 1.0f / (1.0f + 4.0f * stiff_0 * h_21 * 2.0f / m_red_1);
            var i_85 : u32 = u32(0);
            p_44 = _S1682;
            loop
            {
                if(i_85 < u32(4))
                {
                }
                else
                {
                    break;
                }
                if(((i_85 & (u32(1)))) == u32(0))
                {
                    ft_2 = - g1_1;
                }
                else
                {
                    ft_2 = g1_1;
                }
                var s2_4 : f32;
                if(((i_85 & (u32(2)))) == u32(0))
                {
                    s2_4 = - g2_1;
                }
                else
                {
                    s2_4 = g2_1;
                }
                var o4_0 : f32 = open_1 + _S1659 * s2_4 - _S1660 * ft_2;
                if(o4_0 < 0.0f)
                {
                    p_44 = p_44 + vec3<f32>(min((quarter_0 * o4_0 + stiff_0 * (_S1666 + _S1667 * s2_4 - _S1668 * ft_2)) * _S1685, 0.0f)) * vec3<f32>(1.0f, s2_4, - ft_2);
                }
                i_85 = i_85 + u32(1);
            }
        }
        var _S1686 : f32 = p_44.x;
        var hold_0 : f32 = - _S1686 * friction_0;
        if(_S1671)
        {
            var _S1687 : vec2<f32> = vec2<f32>(_S1664, _S1665);
            var sp_0 : f32 = length(_S1687);
            if(sp_0 > 0.0f)
            {
                var _S1688 : vec2<f32> = f_29.xy + vec2<f32>((g_3 * min(hold_0, min(0.10000000149011612f * m_red_1 / h_21, hold_0 / 0.00100000004749745f) * sp_0))) * _S1687 / vec2<f32>(sp_0);
                f_29.x = _S1688.x;
                f_29.y = _S1688.y;
            }
            var _S1689 : vec3<f32> = vec3<f32>(vec2<f32>(_S1656, _S1657), _S1661);
            slip_3.x = _S1689.x;
            slip_3.y = _S1689.y;
            slip_3.z = _S1689.z;
        }
        else
        {
            var _S1690 : vec2<f32> = vec2<f32>(_S1656, _S1657);
            var _S1691 : vec2<f32> = vec2<f32>(ks_2);
            var t_42 : vec2<f32> = _S1691 * (_S1690 - slip_3.xy);
            var size_2 : f32 = length(t_42);
            var t_43 : vec2<f32>;
            if(size_2 > hold_0)
            {
                var t_44 : vec2<f32> = t_42 * vec2<f32>((hold_0 / size_2));
                var _S1692 : vec2<f32> = _S1690 - t_44 / _S1691;
                slip_3.x = _S1692.x;
                slip_3.y = _S1692.y;
                t_43 = t_44;
            }
            else
            {
                t_43 = t_42;
            }
            var grip_0 : f32 = hold_0 * (_S1669 + _S1670) / 6.0f;
            var ft_3 : f32 = kt_5 * (_S1661 - slip_3.z);
            if((abs(ft_3)) > grip_0)
            {
                if(ft_3 < 0.0f)
                {
                    ft_2 = - grip_0;
                }
                else
                {
                    ft_2 = grip_0;
                }
                slip_3[i32(2)] = _S1661 - ft_2 / kt_5;
            }
            else
            {
                ft_2 = ft_3;
            }
            var _S1693 : vec2<f32> = f_29.xy + vec2<f32>(g_3) * t_43;
            f_29.x = _S1693.x;
            f_29.y = _S1693.y;
            c_49[i32(2)] = c_49[i32(2)] + g_3 * ft_2;
        }
        f_29[i32(2)] = f_29[i32(2)] + g_3 * _S1686;
        var _S1694 : vec2<f32> = c_49.xy + vec2<f32>(g_3) * p_44.yz;
        c_49.x = _S1694.x;
        c_49.y = _S1694.y;
    }
    (*j_56).hist_1 = hist_3;
    (*j_56).slip_1 = slip_3;
    (*force_8) = e0_1 * vec3<f32>(f_29.x) + e1_2 * vec3<f32>(f_29.y) + e2_2 * vec3<f32>(f_29.z);
    (*couple_0) = e0_1 * vec3<f32>(c_49.x) + e1_2 * vec3<f32>(c_49.y) + e2_2 * vec3<f32>(c_49.z);
    return;
}

fn sw_pull_on_0( k_146 : SwTile_0,  end_13 : u32,  f_30 : vec3<f32>,  c_50 : vec3<f32>)
{
    var place_15 : u32 = (end_13 & (u32(65535)));
    if(place_15 >= (k_146.count_8))
    {
        return;
    }
    var _S1695 : u32 = u32(12) * place_15;
    var light_3 : vec2<f32> = g_sw_light_0[place_15] * vec2<f32>(1.073741824e+09f);
    var _S1696 : f32 = light_3.x;
    var _S1697 : f32 = f_30.x * _S1696;
    var _S1698 : f32 = f_30.y * _S1696;
    var _S1699 : f32 = f_30.z * _S1696;
    var _S1700 : f32 = light_3.y;
    var _S1701 : f32 = c_50.x * _S1700;
    var _S1702 : f32 = c_50.y * _S1700;
    var _S1703 : f32 = c_50.z * _S1700;
    var low_0 : array<i32, i32(6)>;
    var high_0 : array<i32, i32(6)>;
    var was_0 : array<u32, i32(6)>;
    var words_0 : f32 = floor(_S1697 * 2.32830643653869629e-10f + 0.5f);
    var _S1704 : i32 = i32(round(_S1697 - words_0 * 4.294967296e+09f));
    low_0[u32(0)] = _S1704;
    high_0[u32(0)] = i32(words_0);
    var words_1 : f32 = floor(_S1698 * 2.32830643653869629e-10f + 0.5f);
    low_0[u32(1)] = i32(round(_S1698 - words_1 * 4.294967296e+09f));
    high_0[u32(1)] = i32(words_1);
    var words_2 : f32 = floor(_S1699 * 2.32830643653869629e-10f + 0.5f);
    low_0[u32(2)] = i32(round(_S1699 - words_2 * 4.294967296e+09f));
    high_0[u32(2)] = i32(words_2);
    var words_3 : f32 = floor(_S1701 * 2.32830643653869629e-10f + 0.5f);
    low_0[u32(3)] = i32(round(_S1701 - words_3 * 4.294967296e+09f));
    high_0[u32(3)] = i32(words_3);
    var words_4 : f32 = floor(_S1702 * 2.32830643653869629e-10f + 0.5f);
    low_0[u32(4)] = i32(round(_S1702 - words_4 * 4.294967296e+09f));
    high_0[u32(4)] = i32(words_4);
    var words_5 : f32 = floor(_S1703 * 2.32830643653869629e-10f + 0.5f);
    low_0[u32(5)] = i32(round(_S1703 - words_5 * 4.294967296e+09f));
    high_0[u32(5)] = i32(words_5);
    var _S1705 : u32 = atomicAdd(&(g_sw_sum_0[_S1695]), (bitcast<u32>((_S1704))));
    was_0[u32(0)] = _S1705;
    var _S1706 : u32 = atomicAdd(&(g_sw_sum_0[_S1695 + u32(1)]), (bitcast<u32>((low_0[u32(1)]))));
    was_0[u32(1)] = _S1706;
    var _S1707 : u32 = atomicAdd(&(g_sw_sum_0[_S1695 + u32(2)]), (bitcast<u32>((low_0[u32(2)]))));
    was_0[u32(2)] = _S1707;
    var _S1708 : u32 = atomicAdd(&(g_sw_sum_0[_S1695 + u32(3)]), (bitcast<u32>((low_0[u32(3)]))));
    was_0[u32(3)] = _S1708;
    var _S1709 : u32 = atomicAdd(&(g_sw_sum_0[_S1695 + u32(4)]), (bitcast<u32>((low_0[u32(4)]))));
    was_0[u32(4)] = _S1709;
    var _S1710 : u32 = atomicAdd(&(g_sw_sum_0[_S1695 + u32(5)]), (bitcast<u32>((low_0[u32(5)]))));
    was_0[u32(5)] = _S1710;
    var _S1711 : i32 = high_0[u32(0)] + ((((low_0[u32(0)]) >> (u32(31)))) + select(i32(0), i32(1), (was_0[u32(0)] + (bitcast<u32>((low_0[u32(0)])))) < (bitcast<u32>((low_0[u32(0)])))));
    high_0[u32(0)] = _S1711;
    var past_0 : i32 = (i32(0) | (_S1711));
    var _S1712 : i32 = high_0[u32(1)] + ((((low_0[u32(1)]) >> (u32(31)))) + select(i32(0), i32(1), (was_0[u32(1)] + (bitcast<u32>((low_0[u32(1)])))) < (bitcast<u32>((low_0[u32(1)])))));
    high_0[u32(1)] = _S1712;
    var past_1 : i32 = (past_0 | (_S1712));
    var _S1713 : i32 = high_0[u32(2)] + ((((low_0[u32(2)]) >> (u32(31)))) + select(i32(0), i32(1), (was_0[u32(2)] + (bitcast<u32>((low_0[u32(2)])))) < (bitcast<u32>((low_0[u32(2)])))));
    high_0[u32(2)] = _S1713;
    var past_2 : i32 = (past_1 | (_S1713));
    var _S1714 : i32 = high_0[u32(3)] + ((((low_0[u32(3)]) >> (u32(31)))) + select(i32(0), i32(1), (was_0[u32(3)] + (bitcast<u32>((low_0[u32(3)])))) < (bitcast<u32>((low_0[u32(3)])))));
    high_0[u32(3)] = _S1714;
    var past_3 : i32 = (past_2 | (_S1714));
    var _S1715 : i32 = high_0[u32(4)] + ((((low_0[u32(4)]) >> (u32(31)))) + select(i32(0), i32(1), (was_0[u32(4)] + (bitcast<u32>((low_0[u32(4)])))) < (bitcast<u32>((low_0[u32(4)])))));
    high_0[u32(4)] = _S1715;
    var past_4 : i32 = (past_3 | (_S1715));
    var _S1716 : i32 = high_0[u32(5)] + ((((low_0[u32(5)]) >> (u32(31)))) + select(i32(0), i32(1), (_S1710 + (bitcast<u32>((low_0[u32(5)])))) < (bitcast<u32>((low_0[u32(5)])))));
    high_0[u32(5)] = _S1716;
    var past_5 : i32 = (past_4 | (_S1716));
    var i_86 : u32 = u32(0);
    loop
    {
        var _S1717 : bool;
        if(past_5 != i32(0))
        {
            _S1717 = i_86 < u32(6);
        }
        else
        {
            _S1717 = false;
        }
        if(_S1717)
        {
        }
        else
        {
            break;
        }
        var _S1718 : u32 = atomicAdd(&(g_sw_sum_0[_S1695 + u32(6) + i_86]), (bitcast<u32>((high_0[i_86]))));
        i_86 = i_86 + u32(1);
    }
    return;
}

fn sw_tie_pulls_0( k_147 : SwTile_0,  to_7 : u32,  end_14 : u32,  f_31 : vec3<f32>,  c_51 : vec3<f32>)
{
    if(to_7 < u32(360))
    {
        var _S1719 : u32 = u32(3) * to_7;
        g_sw_pull_0[_S1719] = vec2<u32>((bitcast<u32>((f_31.x))), (bitcast<u32>((f_31.y))));
        g_sw_pull_0[_S1719 + u32(1)] = vec2<u32>((bitcast<u32>((f_31.z))), (bitcast<u32>((c_51.x))));
        g_sw_pull_0[_S1719 + u32(2)] = vec2<u32>((bitcast<u32>((c_51.y))), (bitcast<u32>((c_51.z))));
    }
    else
    {
        sw_pull_on_0(k_147, end_14, f_31, c_51);
    }
    return;
}

fn sw_clear_of_0( p_45 : SwPair_0,  a_37 : vec4<f32>,  b_122 : vec4<f32>) -> bool
{
    return (length(b_122.xyz - a_37.xyz - p_45.lay_0) + (a_37.w + b_122.w) * p_45.reach_1) < (p_45.room_3);
}

struct SwGuest_0
{
     at_72 : vec3<f32>,
     x_45 : vec3<f32>,
     y_12 : vec3<f32>,
     z_5 : vec3<f32>,
};

fn SwGuest_x24init_0( at_73 : vec3<f32>,  x_46 : vec3<f32>,  y_13 : vec3<f32>,  z_6 : vec3<f32>) -> SwGuest_0
{
    var _S1720 : SwGuest_0;
    _S1720.at_72 = at_73;
    _S1720.x_45 = x_46;
    _S1720.y_12 = y_13;
    _S1720.z_5 = z_6;
    return _S1720;
}

fn sw_radius_0( p_46 : SwPiece_0) -> f32
{
    return length(p_46.half_8) + length(p_46.centre_7);
}

fn sw_beside_box_0( g_4 : SwGuest_0,  other_5 : vec3<f32>) -> f32
{
    var by_0 : vec3<f32> = abs(g_4.at_72) - (abs(g_4.x_45) + abs(g_4.y_12) + abs(g_4.z_5)) - other_5;
    return max(by_0.x, max(by_0.y, by_0.z));
}

fn sw_which_0( out_by_0 : vec4<f32>,  clear_0 : f32) -> u32
{
    var _S1721 : u32;
    if((out_by_0.x) < clear_0)
    {
        _S1721 = u32(1);
    }
    else
    {
        _S1721 = u32(0);
    }
    var _S1722 : u32;
    if((out_by_0.y) < clear_0)
    {
        _S1722 = u32(2);
    }
    else
    {
        _S1722 = u32(0);
    }
    var _S1723 : u32 = (_S1721 | (_S1722));
    if((out_by_0.z) < clear_0)
    {
        _S1721 = u32(4);
    }
    else
    {
        _S1721 = u32(0);
    }
    var _S1724 : u32 = (_S1723 | (_S1721));
    if((out_by_0.w) < clear_0)
    {
        _S1721 = u32(8);
    }
    else
    {
        _S1721 = u32(0);
    }
    return (_S1724 | (_S1721));
}

fn sw_apart_0( g_5 : SwGuest_0,  other_6 : vec3<f32>,  clear_1 : f32,  first_15 : u32,  near_3 : ptr<function, u32>) -> f32
{
    var _S1725 : vec4<f32> = vec4<f32>(-1.00000001504746622e+30f);
    var _S1726 : f32 = - g_5.x_45[u32(0)];
    var _S1727 : f32 = - g_5.y_12[u32(0)];
    var corner_0 : vec4<f32> = vec4<f32>(_S1726, g_5.x_45[u32(0)], _S1726, g_5.x_45[u32(0)]) + vec4<f32>(_S1727, _S1727, g_5.y_12[u32(0)], g_5.y_12[u32(0)]);
    var _S1728 : vec4<f32> = vec4<f32>(g_5.z_5[u32(0)]);
    var _S1729 : vec4<f32> = vec4<f32>(0.89999997615814209f);
    var _S1730 : vec4<f32> = vec4<f32>(g_5.at_72[u32(0)]);
    var _S1731 : vec4<f32> = vec4<f32>(other_6[u32(0)]);
    var _S1732 : f32 = - g_5.x_45[u32(1)];
    var _S1733 : f32 = - g_5.y_12[u32(1)];
    var corner_1 : vec4<f32> = vec4<f32>(_S1732, g_5.x_45[u32(1)], _S1732, g_5.x_45[u32(1)]) + vec4<f32>(_S1733, _S1733, g_5.y_12[u32(1)], g_5.y_12[u32(1)]);
    var _S1734 : vec4<f32> = vec4<f32>(g_5.z_5[u32(1)]);
    var _S1735 : vec4<f32> = vec4<f32>(g_5.at_72[u32(1)]);
    var _S1736 : vec4<f32> = vec4<f32>(other_6[u32(1)]);
    var _S1737 : f32 = - g_5.x_45[u32(2)];
    var _S1738 : f32 = - g_5.y_12[u32(2)];
    var corner_2 : vec4<f32> = vec4<f32>(_S1737, g_5.x_45[u32(2)], _S1737, g_5.x_45[u32(2)]) + vec4<f32>(_S1738, _S1738, g_5.y_12[u32(2)], g_5.y_12[u32(2)]);
    var _S1739 : vec4<f32> = vec4<f32>(g_5.z_5[u32(2)]);
    var _S1740 : vec4<f32> = vec4<f32>(g_5.at_72[u32(2)]);
    var _S1741 : vec4<f32> = vec4<f32>(other_6[u32(2)]);
    var out0_0 : vec4<f32> = max(max(max(_S1725, abs(_S1730 + _S1729 * (corner_0 - _S1728)) - _S1731), abs(_S1735 + _S1729 * (corner_1 - _S1734)) - _S1736), abs(_S1740 + _S1729 * (corner_2 - _S1739)) - _S1741);
    var out1_0 : vec4<f32> = max(max(max(_S1725, abs(_S1730 + _S1729 * (corner_0 + _S1728)) - _S1731), abs(_S1735 + _S1729 * (corner_1 + _S1734)) - _S1736), abs(_S1740 + _S1729 * (corner_2 + _S1739)) - _S1741);
    var out2_0 : vec4<f32> = max(max(max(_S1725, abs(_S1730 + vec4<f32>(_S1726, g_5.x_45[u32(0)], _S1727, g_5.y_12[u32(0)])) - _S1731), abs(_S1735 + vec4<f32>(_S1732, g_5.x_45[u32(1)], _S1733, g_5.y_12[u32(1)])) - _S1736), abs(_S1740 + vec4<f32>(_S1737, g_5.x_45[u32(2)], _S1738, g_5.y_12[u32(2)])) - _S1741);
    var out3_0 : vec2<f32> = max(max(max(vec2<f32>(-1.00000001504746622e+30f), abs(vec2<f32>(g_5.at_72[u32(0)]) + vec2<f32>(- g_5.z_5[u32(0)], g_5.z_5[u32(0)])) - vec2<f32>(other_6[u32(0)])), abs(vec2<f32>(g_5.at_72[u32(1)]) + vec2<f32>(- g_5.z_5[u32(1)], g_5.z_5[u32(1)])) - vec2<f32>(other_6[u32(1)])), abs(vec2<f32>(g_5.at_72[u32(2)]) + vec2<f32>(- g_5.z_5[u32(2)], g_5.z_5[u32(2)])) - vec2<f32>(other_6[u32(2)]));
    (*near_3) = ((*near_3) | ((((((((((sw_which_0(out0_0, clear_1)) | ((((sw_which_0(out1_0, clear_1)) << (u32(4))))))) | ((((sw_which_0(out2_0, clear_1)) << (u32(8))))))) | ((((sw_which_0(vec4<f32>(out3_0, 1.00000001504746622e+30f, 1.00000001504746622e+30f), clear_1)) << (u32(12))))))) << (first_15)))));
    var least_3 : vec4<f32> = min(min(out0_0, out1_0), out2_0);
    return min(min(min(least_3.x, least_3.y), min(least_3.z, least_3.w)), min(out3_0.x, out3_0.y));
}

fn sw_hot_room_0( hot_1 : ptr<function, SwHot_0>,  ma_2 : SwMotion_0,  mb_3 : SwMotion_0,  room_6 : f32,  reach_4 : f32)
{
    (*hot_1).pair_0.lay_0 = mb_3.u_21 - ma_2.u_21;
    var _S1742 : f32;
    if(room_6 > 0.0f)
    {
        _S1742 = room_6 + (ma_2.far_0 + mb_3.far_0) * reach_4;
    }
    else
    {
        _S1742 = -1.0f;
    }
    (*hot_1).pair_0.room_3 = _S1742;
    (*hot_1).pair_0.reach_1 = reach_4;
    sw_0[(*hot_1).at_62] = vec4<f32>((*hot_1).pair_0.lay_0, _S1742);
    sw_0[(*hot_1).at_62 + u32(1)][i32(0)] = reach_4;
    return;
}

fn sw_light_0( box_7 : Quat_0,  inv_mass_18 : f32,  inv_inertia_5 : vec3<f32>,  arm_1 : vec3<f32>,  n_33 : vec3<f32>) -> f32
{
    var c_52 : vec3<f32> = rotate_0(conj_0(box_7), cross(arm_1, n_33));
    return inv_mass_18 + dot(c_52 * inv_inertia_5, c_52);
}

fn sw_near_now_0( k_148 : SwTile_0,  o_26 : u32,  hot_2 : ptr<function, SwHot_0>,  pa_7 : SwPiece_0,  pb_9 : SwPiece_0,  ma_3 : SwMotion_0,  mb_4 : SwMotion_0,  h_22 : f32)
{
    var y_14 : bool;
    var _S1743 : f32 = load_fixed_0(o_26).x;
    var qa_0 : Quat_0 = quat_mul_0(ma_3.q_53, pa_7.box_4);
    var qb_2 : Quat_0 = quat_mul_0(mb_4.q_53, pb_9.box_4);
    var ka_10 : vec3<f32> = rotate_0(ma_3.q_53, pa_7.centre_7);
    var kb_11 : vec3<f32> = rotate_0(mb_4.q_53, pb_9.centre_7);
    var way_5 : vec3<f32> = pb_9.rest_1 - pa_7.rest_1 + (mb_4.u_21 - ma_3.u_21);
    var d_46 : vec3<f32> = way_5 + (kb_11 - ka_10);
    var _S1744 : Quat_0 = conj_0(qb_2);
    var turn_0 : Quat_0 = quat_mul_0(_S1744, qa_0);
    var ax_4 : vec3<f32> = rotate_0(turn_0, vec3<f32>(1.0f, 0.0f, 0.0f));
    var ay_0 : vec3<f32> = rotate_0(turn_0, vec3<f32>(0.0f, 1.0f, 0.0f));
    var az_0 : vec3<f32> = rotate_0(turn_0, vec3<f32>(0.0f, 0.0f, 1.0f));
    var bx_0 : vec3<f32> = vec3<f32>(ax_4.x, ay_0.x, az_0.x);
    var by_1 : vec3<f32> = vec3<f32>(ax_4.y, ay_0.y, az_0.y);
    var bz_0 : vec3<f32> = vec3<f32>(ax_4.z, ay_0.z, az_0.z);
    var db_0 : vec3<f32> = rotate_0(_S1744, d_46);
    var da_0 : vec3<f32> = vec3<f32>(dot(ax_4, db_0), dot(ay_0, db_0), dot(az_0, db_0));
    var far_5 : f32 = length(d_46);
    var fresh_2 : bool = (*hot_2).fresh_0;
    var found_1 : f32;
    var _S1745 : bool;
    if((*hot_2).fresh_0)
    {
        var a_in_b_0 : SwGuest_0 = SwGuest_x24init_0((vec3<f32>(0) - db_0), ax_4 * vec3<f32>(pa_7.half_8.x), ay_0 * vec3<f32>(pa_7.half_8.y), az_0 * vec3<f32>(pa_7.half_8.z));
        var b_in_a_0 : SwGuest_0 = SwGuest_x24init_0(da_0, bx_0 * vec3<f32>(pb_9.half_8.x), by_1 * vec3<f32>(pb_9.half_8.y), bz_0 * vec3<f32>(pb_9.half_8.z));
        var reach_5 : f32 = length(way_5) + max(sw_radius_0(pa_7), sw_radius_0(pb_9));
        var clear_2 : f32 = max(((*hot_2).ahead_1.x + (*hot_2).ahead_1.y * reach_5) * 1.00010001659393311f + 0.00000999999974738f - (ma_3.far_0 + mb_4.far_0) * reach_5, 0.0f) + 0.00009999999747379f;
        var _S1746 : f32 = max(sw_beside_box_0(a_in_b_0, pb_9.half_8), sw_beside_box_0(b_in_a_0, pa_7.half_8));
        (*hot_2).set_0 = u32(0);
        if(_S1746 < clear_2)
        {
            var _S1747 : u32 = (*hot_2).set_0;
            var _S1748 : f32 = sw_apart_0(a_in_b_0, pb_9.half_8, clear_2, u32(0), &(_S1747));
            var _S1749 : u32 = _S1747;
            var _S1750 : f32 = sw_apart_0(b_in_a_0, pa_7.half_8, clear_2, u32(14), &(_S1749));
            (*hot_2).set_0 = _S1749;
            found_1 = min(_S1748, _S1750);
        }
        else
        {
            found_1 = _S1746;
        }
        (*hot_2).fresh_0 = false;
        var room_7 : f32 = max(found_1, far_5 - length(pa_7.half_8) - length(pb_9.half_8)) - 0.00009999999747379f;
        if(((*hot_2).part_0) == u32(0))
        {
            sw_0[o_26 + u32(2)][i32(0)] = (bitcast<f32>(((*hot_2).set_0)));
            if(room_7 > 0.0f)
            {
                _S1745 = true;
            }
            else
            {
                _S1745 = ((*hot_2).pair_0.room_3) > 0.0f;
            }
            if(_S1745)
            {
                sw_hot_room_0(&((*hot_2)), ma_3, mb_4, room_7, reach_5);
            }
        }
    }
    var _S1751 : vec3<f32> = vec3<f32>(max(far_5, 9.99999971718068537e-10f));
    var la_1 : vec3<f32> = abs(da_0) / _S1751;
    var lb_1 : vec3<f32> = abs(db_0) / _S1751;
    var _S1752 : f32 = 4.0f * min(dot(la_1, pa_7.half_8.yzx * pa_7.half_8.zxy), dot(lb_1, pb_9.half_8.yzx * pb_9.half_8.zxy)) / (dot(la_1, pa_7.half_8) / pa_7.modulus_3 + dot(lb_1, pb_9.half_8) / pb_9.modulus_3);
    var crowd_0 : bool = (countOneBits((*hot_2).set_0)) > u32(10);
    var _S1753 : i32;
    if(crowd_0)
    {
        _S1753 = i32(0);
    }
    else
    {
        _S1753 = i32(1);
    }
    var _S1754 : u32 = u32(_S1753);
    var many_0 : u32 = u32(10);
    var go_0 : u32 = _S1754;
    var push_1 : u32 = u32(0);
    loop
    {
        if(go_0 < u32(2))
        {
        }
        else
        {
            break;
        }
        var own_4 : u32 = (*hot_2).part_0;
        var push_2 : u32 = push_1;
        loop
        {
            if(own_4 < u32(4))
            {
            }
            else
            {
                break;
            }
            var _S1755 : u32 = own_4;
            if(crowd_0)
            {
                _S1745 = ((*hot_2).part_0) != u32(0);
            }
            else
            {
                _S1745 = false;
            }
            var _S1756 : bool;
            if(_S1745)
            {
                _S1756 = true;
            }
            else
            {
                if(!fresh_2)
                {
                    _S1756 = ((((*hot_2).set_0) & ((SW_PART_0[_S1755])))) == u32(0);
                }
                else
                {
                    _S1756 = false;
                }
            }
            var _S1757 : u32;
            var push_3 : u32;
            if(_S1756)
            {
                push_3 = push_2;
                if(crowd_0)
                {
                    _S1757 = u32(1);
                }
                else
                {
                    _S1757 = (*hot_2).parts_1;
                }
                own_4 = own_4 + _S1757;
                push_2 = push_3;
                continue;
            }
            var _S1758 : u32 = o_26 + u32(4);
            var _S1759 : u32 = _S1758 + own_4;
            if(own_4 < u32(3))
            {
                _S1757 = _S1758 + u32(4) + own_4;
            }
            else
            {
                _S1757 = o_26 + u32(1);
            }
            var at_74 : array<u32, i32(2)> = array<u32, i32(2)>( _S1759, _S1757 );
            var kept_4 : array<vec4<f32>, i32(2)> = array<vec4<f32>, i32(2)>( sw_0[_S1759], sw_0[_S1757] );
            var held_4 : u32 = (bitcast<u32>((sw_0[_S1757].w)));
            var _S1760 : vec3<f32> = vec3<f32>(0.0f);
            var mine_1 : u32 = (((*hot_2).set_0) & ((SW_PART_0[_S1755])));
            var inside_1 : u32 = u32(0);
            push_3 = push_2;
            var force_9 : vec3<f32> = _S1760;
            var couple_a_0 : vec3<f32> = _S1760;
            var couple_b_0 : vec3<f32> = _S1760;
            loop
            {
                if(mine_1 != u32(0))
                {
                }
                else
                {
                    break;
                }
                var i_87 : u32 = firstbitlow_0(mine_1);
                var of_a_0 : bool = i_87 < u32(14);
                var s_76 : vec3<f32> = sw_sample_0(select(pb_9.half_8, pa_7.half_8, of_a_0), select(i_87 - u32(14), i_87, of_a_0));
                var l_19 : vec3<f32> = select(da_0, (vec3<f32>(0) - db_0), of_a_0) + select(bx_0, ax_4, of_a_0) * vec3<f32>(s_76.x) + select(by_1, ay_0, of_a_0) * vec3<f32>(s_76.y) + select(bz_0, az_0, of_a_0) * vec3<f32>(s_76.z);
                var in_by_0 : vec3<f32> = select(pa_7.half_8, pb_9.half_8, of_a_0) - abs(l_19);
                var _S1761 : f32 = in_by_0.x;
                var _S1762 : f32 = in_by_0.y;
                var _S1763 : f32 = min(_S1761, min(_S1762, in_by_0.z));
                if(_S1763 <= 0.0f)
                {
                    mine_1 = (mine_1 & ((mine_1 - u32(1))));
                    continue;
                }
                var x_47 : bool = _S1761 <= _S1763;
                if(!x_47)
                {
                    y_14 = _S1762 <= _S1763;
                }
                else
                {
                    y_14 = false;
                }
                var _S1764 : f32 = select(0.0f, f32((i32(sign((l_19.x))))), x_47);
                var _S1765 : f32 = select(0.0f, f32((i32(sign((l_19.y))))), y_14);
                var _S1766 : bool;
                if(x_47)
                {
                    _S1766 = true;
                }
                else
                {
                    _S1766 = y_14;
                }
                var box_8 : Quat_0 = quat_of_0(select(quat_vec_0(qa_0), quat_vec_0(qb_2), of_a_0));
                var n_34 : vec3<f32> = rotate_0(box_8, vec3<f32>(_S1764, _S1765, select(f32((i32(sign((l_19.z))))), 0.0f, _S1766)) * vec3<f32>(select(-1.0f, 1.0f, of_a_0)));
                var l_20 : vec3<f32> = rotate_0(box_8, l_19);
                var from_a_1 : vec3<f32> = l_20 + select(ka_10, d_46 + ka_10, of_a_0);
                var from_b_1 : vec3<f32> = l_20 + select(kb_11 - d_46, kb_11, of_a_0);
                var rate_4 : vec3<f32> = ma_3.v_29 + cross(ma_3.w_25, from_a_1) - (mb_4.v_29 + cross(mb_4.w_25, from_b_1));
                var slot_35 : u32 = countOneBits(((SW_PART_0[_S1755]) & ((((u32(1) << (i_87))) - u32(1)))));
                var _S1767 : u32 = slot_35 % u32(4);
                var was_1 : f32 = select(-1.0f, kept_4[slot_35 / u32(4)][_S1767], ((((held_4 >> (slot_35))) & (u32(1)))) != u32(0));
                if(_S1763 > (2.0f * abs(dot(rate_4, n_34)) * h_22 + 9.99999997475242708e-07f))
                {
                    found_1 = _S1763;
                }
                else
                {
                    found_1 = 0.0f;
                }
                var _S1768 : f32;
                if(was_1 >= 0.0f)
                {
                    _S1768 = was_1;
                }
                else
                {
                    _S1768 = found_1;
                }
                var _S1769 : f32 = min(_S1768, _S1763);
                var inside_2 : u32 = (inside_1 | (((u32(1) << (slot_35)))));
                var _S1770 : bool;
                if(go_0 == u32(1))
                {
                    _S1770 = _S1769 != was_1;
                }
                else
                {
                    _S1770 = false;
                }
                if(_S1770)
                {
                    sw_0[at_74[slot_35 / u32(4)]][_S1767] = _S1769;
                }
                if(_S1763 <= _S1769)
                {
                    inside_1 = inside_2;
                    mine_1 = (mine_1 & ((mine_1 - u32(1))));
                    continue;
                }
                var _S1771 : u32 = push_3 + u32(1);
                var light_4 : f32 = sw_light_0(qa_0, pa_7.inv_mass_16, pa_7.inv_inertia_2, from_a_1, n_34) + sw_light_0(qb_2, pb_9.inv_mass_16, pb_9.inv_inertia_2, from_b_1, n_34);
                var _S1772 : bool;
                if(go_0 == u32(0))
                {
                    _S1772 = true;
                }
                else
                {
                    _S1772 = light_4 <= 0.0f;
                }
                if(_S1772)
                {
                    inside_1 = inside_2;
                    push_3 = _S1771;
                    mine_1 = (mine_1 & ((mine_1 - u32(1))));
                    continue;
                }
                var _S1773 : f32 = f32(many_0);
                var stiff_one_0 : f32 = _S1752 / _S1773;
                var split_3 : f32 = _S1773 * light_4;
                var f_32 : vec3<f32> = sw_shove_here_0(stiff_one_0, 2.0f * params_0.sw_loose_0 * sqrt(stiff_one_0 / light_4), _S1763 - _S1769, rate_4, n_34, split_3, 0.40000000596046448f / (h_22 * split_3), _S1743, h_22);
                var force_10 : vec3<f32> = force_9 + f_32;
                var couple_a_1 : vec3<f32> = couple_a_0 + cross(from_a_1, f_32);
                var couple_b_1 : vec3<f32> = couple_b_0 + cross(from_b_1, f_32);
                inside_1 = inside_2;
                push_3 = _S1771;
                force_9 = force_10;
                couple_a_0 = couple_a_1;
                couple_b_0 = couple_b_1;
                mine_1 = (mine_1 & ((mine_1 - u32(1))));
            }
            if(go_0 == u32(1))
            {
                y_14 = inside_1 != held_4;
            }
            else
            {
                y_14 = false;
            }
            if(y_14)
            {
                sw_0[_S1757][i32(3)] = (bitcast<f32>((inside_1)));
            }
            if((any((force_9 != vec3<f32>(0.0f)))))
            {
                sw_pull_on_0(k_148, (*hot_2).pair_0.a_29, force_9, couple_a_0);
                sw_pull_on_0(k_148, (*hot_2).pair_0.b_118, (vec3<f32>(0) - force_9), (vec3<f32>(0) - couple_b_0));
            }
            if(crowd_0)
            {
                _S1757 = u32(1);
            }
            else
            {
                _S1757 = (*hot_2).parts_1;
            }
            own_4 = own_4 + _S1757;
            push_2 = push_3;
        }
        var _S1774 : u32 = max(push_2, u32(10));
        var _S1775 : u32 = go_0 + u32(1);
        many_0 = _S1774;
        go_0 = _S1775;
        push_1 = push_2;
    }
    return;
}

fn sw_meet_0( o_27 : u32,  pa_8 : SwPiece_0,  pb_10 : SwPiece_0,  ma_4 : SwMotion_0,  mb_5 : SwMotion_0,  h_23 : f32,  force_11 : ptr<function, vec3<f32>>,  from_a_2 : ptr<function, vec3<f32>>,  from_b_2 : ptr<function, vec3<f32>>,  room_8 : ptr<function, f32>,  reach_6 : ptr<function, f32>)
{
    var _S1776 : vec4<f32> = load_fixed_0(o_27 + u32(1));
    var _S1777 : vec4<f32> = load_fixed_0(o_27 + u32(2));
    var n_35 : vec3<f32> = load_fixed_0(o_27 + u32(3)).xyz;
    var _S1778 : vec3<f32> = load_fixed_0(o_27).xyz;
    var la_2 : vec3<f32> = sw_turn_less_0(ma_4.q_53, _S1778);
    var _S1779 : vec3<f32> = _S1776.xyz;
    var lb_2 : vec3<f32> = sw_turn_less_0(mb_5.q_53, _S1779);
    var gap_3 : vec3<f32> = _S1777.xyz + (mb_5.u_21 + lb_2 - (ma_4.u_21 + la_2));
    var _S1780 : vec3<f32> = vec3<f32>(0.5f) * gap_3;
    (*from_a_2) = _S1778 + la_2 + _S1780;
    (*from_b_2) = _S1779 + lb_2 - _S1780;
    (*force_11) = vec3<f32>(0.0f);
    var _S1781 : f32 = dot(gap_3, n_35);
    var _S1782 : f32 = max(- _S1781, 0.0f);
    var _S1783 : u32 = o_27 + u32(9);
    var slack_2 : f32 = sw_0[_S1783].x;
    var slack_3 : f32;
    if(_S1782 < slack_2)
    {
        sw_0[_S1783][i32(0)] = _S1782;
        slack_3 = _S1782;
    }
    else
    {
        slack_3 = slack_2;
    }
    var _S1784 : f32 = max(1.0f - length(gap_3 - n_35 * vec3<f32>(_S1781)) / load_fixed_0(o_27 + u32(4)).x, 0.0f);
    (*room_8) = _S1781 - 0.00009999999747379f;
    (*reach_6) = max(length(_S1778), length(_S1779));
    var _S1785 : bool;
    if(_S1782 <= slack_3)
    {
        _S1785 = true;
    }
    else
    {
        _S1785 = _S1784 <= 0.0f;
    }
    if(_S1785)
    {
        return;
    }
    var rate_5 : vec3<f32> = mb_5.v_29 + cross(mb_5.w_25, (*from_b_2)) - (ma_4.v_29 + cross(ma_4.w_25, (*from_a_2)));
    var light_a_0 : f32 = sw_light_0(quat_mul_0(ma_4.q_53, pa_8.box_4), pa_8.inv_mass_16, pa_8.inv_inertia_2, (*from_a_2), n_35);
    var light_b_0 : f32 = sw_light_0(quat_mul_0(mb_5.q_53, pb_10.box_4), pb_10.inv_mass_16, pb_10.inv_inertia_2, (*from_b_2), n_35);
    var light_5 : f32 = light_a_0 + light_b_0;
    if(light_5 <= 0.0f)
    {
        return;
    }
    var split_4 : f32 = light_a_0 * f32(max(((pa_8.sides_3) >> (u32(16))), u32(4))) + light_b_0 * f32(max(((pb_10.sides_3) >> (u32(16))), u32(4)));
    var k_149 : f32 = _S1776.w * _S1784;
    (*force_11) = (vec3<f32>(0) - sw_shove_0(k_149, 2.0f * params_0.sw_loose_0 * sqrt(k_149 * (1.0f / light_5)), _S1782 - slack_3, rate_5, n_35, split_4, 0.40000000596046448f / (h_23 * split_4), _S1777.w, h_23));
    return;
}

fn sw_hot_now_0( k_150 : SwTile_0,  hot_3 : ptr<function, SwHot_0>,  h_24 : f32)
{
    var _S1786 : bool;
    if((*hot_3).points_0)
    {
        if(!(*hot_3).fresh_0)
        {
            _S1786 = ((*hot_3).set_0) == u32(0);
        }
        else
        {
            _S1786 = false;
        }
    }
    else
    {
        _S1786 = sw_clear_of_0((*hot_3).pair_0, sw_end_place_0(k_150, (*hot_3).pair_0.a_29), sw_end_place_0(k_150, (*hot_3).pair_0.b_118));
    }
    if(_S1786)
    {
        return;
    }
    var o_28 : u32 = sw_side_at_0(k_150, (*hot_3).pair_0.side_17);
    var pa_9 : SwPiece_0 = sw_piece_of_0(sw_piece_0((((*hot_3).pair_0.a_29) >> (u32(16)))));
    var pb_11 : SwPiece_0 = sw_piece_of_0(sw_piece_0((((*hot_3).pair_0.b_118) >> (u32(16)))));
    var ma_5 : SwMotion_0 = sw_end_now_0(k_150, (*hot_3).pair_0.a_29);
    var mb_6 : SwMotion_0 = sw_end_now_0(k_150, (*hot_3).pair_0.b_118);
    if((*hot_3).points_0)
    {
        sw_near_now_0(k_150, o_28, &((*hot_3)), pa_9, pb_11, ma_5, mb_6, h_24);
        return;
    }
    var force_12 : vec3<f32>;
    var from_a_3 : vec3<f32>;
    var from_b_3 : vec3<f32>;
    var room_9 : f32;
    var reach_7 : f32;
    sw_meet_0(o_28, pa_9, pb_11, ma_5, mb_6, h_24, &(force_12), &(from_a_3), &(from_b_3), &(room_9), &(reach_7));
    if((any((force_12 != vec3<f32>(0.0f)))))
    {
        sw_pull_on_0(k_150, (*hot_3).pair_0.a_29, force_12, cross(from_a_3, force_12));
        sw_pull_on_0(k_150, (*hot_3).pair_0.b_118, (vec3<f32>(0) - force_12), (vec3<f32>(0) - cross(from_b_3, force_12)));
    }
    if(room_9 > 0.0f)
    {
        _S1786 = true;
    }
    else
    {
        _S1786 = ((*hot_3).pair_0.room_3) > 0.0f;
    }
    if(_S1786)
    {
        sw_hot_room_0(&((*hot_3)), ma_5, mb_6, room_9, reach_7);
    }
    return;
}

fn sw_summed_0( place_16 : u32,  v_43 : ptr<function, vec3<f32>>,  w_34 : ptr<function, vec3<f32>>)
{
    var _S1787 : u32 = u32(12) * place_16;
    var x_48 : array<f32, i32(6)>;
    var _S1788 : u32 = atomicLoad(&(g_sw_sum_0[_S1787]));
    var _S1789 : f32 = f32((bitcast<i32>(((_S1788 ^ (u32(2147483648))))))) * 9.31322574615478516e-10f;
    var _S1790 : u32 = atomicLoad(&(g_sw_sum_0[_S1787 + u32(6)]));
    x_48[u32(0)] = _S1789 + f32((bitcast<i32>((_S1790)))) * 4.0f;
    var at_75 : u32 = _S1787 + u32(1);
    var _S1791 : u32 = atomicLoad(&(g_sw_sum_0[at_75]));
    var _S1792 : f32 = f32((bitcast<i32>(((_S1791 ^ (u32(2147483648))))))) * 9.31322574615478516e-10f;
    var _S1793 : u32 = atomicLoad(&(g_sw_sum_0[at_75 + u32(6)]));
    x_48[u32(1)] = _S1792 + f32((bitcast<i32>((_S1793)))) * 4.0f;
    var at_76 : u32 = _S1787 + u32(2);
    var _S1794 : u32 = atomicLoad(&(g_sw_sum_0[at_76]));
    var _S1795 : f32 = f32((bitcast<i32>(((_S1794 ^ (u32(2147483648))))))) * 9.31322574615478516e-10f;
    var _S1796 : u32 = atomicLoad(&(g_sw_sum_0[at_76 + u32(6)]));
    x_48[u32(2)] = _S1795 + f32((bitcast<i32>((_S1796)))) * 4.0f;
    var at_77 : u32 = _S1787 + u32(3);
    var _S1797 : u32 = atomicLoad(&(g_sw_sum_0[at_77]));
    var _S1798 : f32 = f32((bitcast<i32>(((_S1797 ^ (u32(2147483648))))))) * 9.31322574615478516e-10f;
    var _S1799 : u32 = atomicLoad(&(g_sw_sum_0[at_77 + u32(6)]));
    x_48[u32(3)] = _S1798 + f32((bitcast<i32>((_S1799)))) * 4.0f;
    var at_78 : u32 = _S1787 + u32(4);
    var _S1800 : u32 = atomicLoad(&(g_sw_sum_0[at_78]));
    var _S1801 : f32 = f32((bitcast<i32>(((_S1800 ^ (u32(2147483648))))))) * 9.31322574615478516e-10f;
    var _S1802 : u32 = atomicLoad(&(g_sw_sum_0[at_78 + u32(6)]));
    x_48[u32(4)] = _S1801 + f32((bitcast<i32>((_S1802)))) * 4.0f;
    var at_79 : u32 = _S1787 + u32(5);
    var _S1803 : u32 = atomicLoad(&(g_sw_sum_0[at_79]));
    var _S1804 : f32 = f32((bitcast<i32>(((_S1803 ^ (u32(2147483648))))))) * 9.31322574615478516e-10f;
    var _S1805 : u32 = atomicLoad(&(g_sw_sum_0[at_79 + u32(6)]));
    x_48[u32(5)] = _S1804 + f32((bitcast<i32>((_S1805)))) * 4.0f;
    (*v_43) = vec3<f32>(x_48[i32(0)], x_48[i32(1)], x_48[i32(2)]);
    (*w_34) = vec3<f32>(x_48[i32(3)], x_48[i32(4)], x_48[i32(5)]);
    return;
}

fn sw_add_pulls_0( to_8 : u32,  many_1 : u32,  force_13 : ptr<function, vec3<f32>>,  couple_1 : ptr<function, vec3<f32>>)
{
    var i_88 : u32 = u32(0);
    loop
    {
        var _S1806 : bool = i_88 < many_1;
        if(_S1806)
        {
        }
        else
        {
            break;
        }
        var w_35 : array<vec2<u32>, i32(12)>;
        var _S1807 : u32 = u32(3) * (to_8 + i_88);
        w_35[u32(0)] = g_sw_pull_0[min(_S1807, u32(1079))];
        var _S1808 : vec2<u32> = g_sw_pull_0[min(_S1807 + u32(1), u32(1079))];
        w_35[u32(1)] = g_sw_pull_0[min(_S1807 + u32(1), u32(1079))];
        var _S1809 : vec2<u32> = g_sw_pull_0[min(_S1807 + u32(2), u32(1079))];
        w_35[u32(2)] = g_sw_pull_0[min(_S1807 + u32(2), u32(1079))];
        var _S1810 : vec2<u32> = g_sw_pull_0[min(_S1807 + u32(3), u32(1079))];
        w_35[u32(3)] = g_sw_pull_0[min(_S1807 + u32(3), u32(1079))];
        var _S1811 : vec2<u32> = g_sw_pull_0[min(_S1807 + u32(4), u32(1079))];
        w_35[u32(4)] = g_sw_pull_0[min(_S1807 + u32(4), u32(1079))];
        var _S1812 : vec2<u32> = g_sw_pull_0[min(_S1807 + u32(5), u32(1079))];
        w_35[u32(5)] = g_sw_pull_0[min(_S1807 + u32(5), u32(1079))];
        var _S1813 : vec2<u32> = g_sw_pull_0[min(_S1807 + u32(6), u32(1079))];
        w_35[u32(6)] = g_sw_pull_0[min(_S1807 + u32(6), u32(1079))];
        var _S1814 : vec2<u32> = g_sw_pull_0[min(_S1807 + u32(7), u32(1079))];
        w_35[u32(7)] = g_sw_pull_0[min(_S1807 + u32(7), u32(1079))];
        var _S1815 : vec2<u32> = g_sw_pull_0[min(_S1807 + u32(8), u32(1079))];
        w_35[u32(8)] = g_sw_pull_0[min(_S1807 + u32(8), u32(1079))];
        var _S1816 : vec2<u32> = g_sw_pull_0[min(_S1807 + u32(9), u32(1079))];
        w_35[u32(9)] = g_sw_pull_0[min(_S1807 + u32(9), u32(1079))];
        var _S1817 : vec2<u32> = g_sw_pull_0[min(_S1807 + u32(10), u32(1079))];
        w_35[u32(10)] = g_sw_pull_0[min(_S1807 + u32(10), u32(1079))];
        var _S1818 : vec2<u32> = g_sw_pull_0[min(_S1807 + u32(11), u32(1079))];
        w_35[u32(11)] = g_sw_pull_0[min(_S1807 + u32(11), u32(1079))];
        var _S1819 : vec3<f32> = vec3<f32>(0.0f);
        (*force_13) = (*force_13) + select(_S1819, vec3<f32>((bitcast<f32>((g_sw_pull_0[min(_S1807, u32(1079))].x))), (bitcast<f32>((g_sw_pull_0[min(_S1807, u32(1079))].y))), (bitcast<f32>((g_sw_pull_0[min(_S1807 + u32(1), u32(1079))].x)))), _S1806);
        (*couple_1) = (*couple_1) + select(_S1819, vec3<f32>((bitcast<f32>((_S1808.y))), (bitcast<f32>((_S1809.x))), (bitcast<f32>((_S1809.y)))), _S1806);
        var there_1 : bool = (i_88 + u32(1)) < many_1;
        (*force_13) = (*force_13) + select(_S1819, vec3<f32>((bitcast<f32>((_S1810.x))), (bitcast<f32>((_S1810.y))), (bitcast<f32>((_S1811.x)))), there_1);
        (*couple_1) = (*couple_1) + select(_S1819, vec3<f32>((bitcast<f32>((_S1811.y))), (bitcast<f32>((_S1812.x))), (bitcast<f32>((_S1812.y)))), there_1);
        var there_2 : bool = (i_88 + u32(2)) < many_1;
        (*force_13) = (*force_13) + select(_S1819, vec3<f32>((bitcast<f32>((_S1813.x))), (bitcast<f32>((_S1813.y))), (bitcast<f32>((_S1814.x)))), there_2);
        (*couple_1) = (*couple_1) + select(_S1819, vec3<f32>((bitcast<f32>((_S1814.y))), (bitcast<f32>((_S1815.x))), (bitcast<f32>((_S1815.y)))), there_2);
        var there_3 : bool = (i_88 + u32(3)) < many_1;
        (*force_13) = (*force_13) + select(_S1819, vec3<f32>((bitcast<f32>((_S1816.x))), (bitcast<f32>((_S1816.y))), (bitcast<f32>((_S1817.x)))), there_3);
        (*couple_1) = (*couple_1) + select(_S1819, vec3<f32>((bitcast<f32>((_S1817.y))), (bitcast<f32>((_S1818.x))), (bitcast<f32>((_S1818.y)))), there_3);
        i_88 = i_88 + u32(4);
    }
    return;
}

fn sw_give_hits_0( at_80 : u32,  mark_10 : u32,  m_39 : u32)
{
    var i_89 : u32 = u32(0);
    var tops_3 : u32 = u32(0);
    loop
    {
        if(i_89 < u32(6))
        {
        }
        else
        {
            break;
        }
        var x_49 : u32 = atomicLoad(&(g_sw_acc_0[u32(6) * m_39 + i_89]));
        var _S1820 : u32 = atomicExchange(&(atom_0[at_80 + i_89]), (((x_49 & (u32(2147483647)))) | (mark_10)));
        var tops_4 : u32 = (tops_3 | (((((x_49 >> (u32(31)))) << (i_89)))));
        i_89 = i_89 + u32(1);
        tops_3 = tops_4;
    }
    var _S1821 : u32 = atomicExchange(&(atom_0[at_80 + u32(6)]), (tops_3 | (mark_10)));
    return;
}

fn a_sw_acc_0( m_40 : u32) -> u32
{
    return a_sw_mu_0() + u32(128) + u32(6) * m_40;
}

struct SwWhole_0
{
     tiles_1 : u32,
     pieces_1 : u32,
     strikers_3 : u32,
     h_25 : f32,
     end_15 : f32,
     pass_1 : f32,
     patience_2 : u32,
     limit_0 : u32,
};

fn sw_tile_go_0( a_38 : SwWhole_0,  id_128 : u32,  lane_4 : u32) -> u32
{
    var others_2 : u32;
    var w_36 : u32;
    var _S1822 : u32;
    var _S1823 : bool;
    var beside_0 : bool;
    var words_6 : u32 = a_sw_tile_0(id_128);
    var _S1824 : u32 = atomicLoad(&(atom_0[words_6]));
    var _S1825 : u32 = words_6 + u32(1);
    var _S1826 : u32 = atomicLoad(&(atom_0[_S1825]));
    var _S1827 : u32 = atomicLoad(&(atom_0[words_6 + u32(2)]));
    var _S1828 : u32 = atomicLoad(&(atom_0[words_6 + u32(3)]));
    var has_1 : vec4<u32> = group_uniform4_0(vec4<u32>(_S1824, _S1826, _S1827, _S1828), lane_4);
    var _S1829 : u32 = atomicLoad(&(atom_0[words_6 + u32(4)]));
    var _S1830 : u32 = atomicLoad(&(atom_0[words_6 + u32(5)]));
    var _S1831 : u32 = words_6 + u32(6);
    var _S1832 : u32 = atomicLoad(&(atom_0[_S1831]));
    var _S1833 : u32 = atomicLoad(&(atom_0[words_6 + u32(7)]));
    var lists_0 : vec4<u32> = group_uniform4_0(vec4<u32>(_S1829, _S1830, _S1832, _S1833), lane_4);
    var k_151 : SwTile_0;
    k_151.id_127 = id_128;
    var _S1834 : u32 = lists_0.w;
    k_151.first_14 = (_S1834 >> (u32(8)));
    k_151.count_8 = (((_S1834 >> (u32(1)))) & (u32(127)));
    var _S1835 : u32 = has_1.z;
    k_151.beyond_0 = sw_beyond_0(_S1835);
    k_151.sides_4 = sw_side_0(u32(0));
    k_151.others_0 = a_sw_other_0(_S1835);
    k_151.outs_0 = a_sw_out_0(u32(0), u32(0));
    k_151.hits_0 = a_sw_hits_0(u32(0), u32(0), u32(0));
    k_151.tiles_0 = a_sw_tile_0(u32(0));
    k_151.s_68 = has_1.x;
    var _S1836 : f32 = (bitcast<f32>((has_1.y)));
    k_151.t_37 = _S1836;
    if((_S1836 + a_38.h_25) > (a_38.end_15))
    {
        return u32(0);
    }
    var begin_0 : u32 = k_151.s_68;
    var _S1837 : u32 = _S1835 + has_1.w - u32(1);
    var known_0 : u32 = sw_known_0(u32(0));
    var joints_0 : u32 = lists_0.x;
    var _S1838 : u32 = lists_0.y;
    var _S1839 : u32 = lists_0.z;
    var strikers_4 : u32;
    if(((_S1834 & (u32(1)))) != u32(0))
    {
        strikers_4 = a_38.strikers_3;
    }
    else
    {
        strikers_4 = u32(0);
    }
    var at_81 : u32 = sw_piece_0(k_151.first_14 + lane_4);
    var _S1840 : vec2<f32> = vec2<f32>(0.0f);
    var _S1841 : vec4<f32> = vec4<f32>(0.0f);
    var _S1842 : vec4<u32> = vec4<u32>(vec4<i32>(i32(0)));
    var _S1843 : vec3<f32> = vec3<f32>(0.0f);
    var line_2 : SwLine_0 = SwLine_x24init_0(_S1843, 0.0f, _S1843, 0.0f, _S1840);
    var tie_0 : u32;
    var ties_0 : u32;
    var first_side_1 : u32;
    var slack_4 : f32;
    var inv_mass_19 : f32;
    var still_1 : bool;
    var light_6 : vec2<f32>;
    var p5_0 : vec4<f32>;
    var shapes_0 : vec4<u32>;
    if(lane_4 < (k_151.count_8))
    {
        var piece_2 : SwPiece_0 = sw_piece_of_0(at_81);
        var _S1844 : bool = (piece_2.inv_mass_16) > 0.0f;
        if(_S1844)
        {
            slack_4 = max(piece_2.inv_inertia_2.x, max(piece_2.inv_inertia_2.y, piece_2.inv_inertia_2.z));
        }
        else
        {
            slack_4 = 0.0f;
        }
        var light_7 : vec2<f32> = vec2<f32>(piece_2.inv_mass_16, slack_4) * vec2<f32>(a_38.h_25);
        g_sw_light_0[lane_4] = light_7;
        var _S1845 : vec4<f32> = load_fixed_0(at_81 + u32(5));
        var mask_1 : u32 = a_sw_mask_0((bitcast<u32>((_S1845.y))));
        var _S1846 : u32 = atomicLoad(&(atom_0[mask_1]));
        var _S1847 : u32 = atomicLoad(&(atom_0[mask_1 + u32(1)]));
        var _S1848 : u32 = atomicLoad(&(atom_0[mask_1 + u32(2)]));
        var _S1849 : u32 = atomicLoad(&(atom_0[mask_1 + u32(3)]));
        var _S1850 : vec4<u32> = vec4<u32>(_S1846, _S1847, _S1848, _S1849);
        var m_41 : SwMotion_0 = sw_motion_0(at_81 + u32(6));
        sw_keep_0(lane_4, m_41, m_41.far_0);
        if(begin_0 != u32(0))
        {
            var x_50 : u32 = atomicLoad(&(atom_0[a_sw_ties_0(k_151.first_14 + lane_4)]));
            var _S1851 : u32 = (x_50 & (u32(65535)));
            var _S1852 : u32 = (x_50 >> (u32(16)));
            var _S1853 : f32 = sw_0[at_81 + u32(14)].w;
            line_2.v_37 = sw_0[at_81 + u32(10)].xyz;
            line_2.spin_1 = sw_0[at_81 + u32(10)].w;
            line_2.off_3 = sw_0[at_81 + u32(11)].xyz;
            line_2.far_1 = sw_0[at_81 + u32(11)].w;
            line_2.may_0 = sw_0[at_81 + u32(12)].xy;
            slack_4 = _S1853;
            tie_0 = _S1852;
            ties_0 = _S1851;
        }
        else
        {
            line_2.v_37 = m_41.v_29;
            line_2.spin_1 = length(m_41.w_25);
            line_2.may_0 = vec2<f32>(0.00019999999494758f, 0.00100000004749745f);
            tie_0 = u32(0);
            loop
            {
                if(tie_0 < (((piece_2.sides_3) & (u32(65535)))))
                {
                    still_1 = (((bitcast<u32>((load_fixed_0(sw_side_0(piece_2.first_13 + tie_0)).w))) & (u32(536870912)))) == u32(0);
                }
                else
                {
                    still_1 = false;
                }
                if(still_1)
                {
                }
                else
                {
                    break;
                }
                tie_0 = tie_0 + u32(1);
            }
            g_sw_from_0[lane_4] = tie_0;
            var _S1854 : u32 = tie_0;
            slack_4 = 1.00000001504746622e+30f;
            tie_0 = u32(0);
            ties_0 = _S1854;
        }
        if(_S1844)
        {
            light_6 = sw_line_stray_0(line_2, m_41, f32(u32(8) - begin_0 % u32(8)) * a_38.h_25);
        }
        else
        {
            light_6 = _S1840;
        }
        g_sw_stray_0[lane_4] = light_6;
        first_side_1 = piece_2.first_13;
        p5_0 = _S1845;
        shapes_0 = _S1850;
        inv_mass_19 = piece_2.inv_mass_16;
        light_6 = light_7;
    }
    else
    {
        tie_0 = u32(0);
        ties_0 = u32(0);
        first_side_1 = u32(0);
        p5_0 = _S1841;
        slack_4 = 1.00000001504746622e+30f;
        shapes_0 = _S1842;
        inv_mass_19 = 0.0f;
        light_6 = _S1840;
    }
    var m_42 : u32 = lane_4;
    loop
    {
        if(m_42 < strikers_4)
        {
        }
        else
        {
            break;
        }
        if(begin_0 == u32(0))
        {
            others_2 = sw_mover_0(m_42) + u32(4);
        }
        else
        {
            others_2 = sw_tile_mover_0(id_128, m_42);
        }
        var s_77 : SwMotion_0 = sw_motion_0(others_2);
        sw_keep_0(k_151.count_8 + m_42, s_77, s_77.t_26);
        w_36 = u32(0);
        loop
        {
            if(w_36 < u32(6))
            {
            }
            else
            {
                break;
            }
            atomicStore(&(g_sw_acc_0[u32(6) * m_42 + w_36]), u32(0));
            w_36 = w_36 + u32(1);
        }
        if(begin_0 != u32(0))
        {
            sw_take_hits_0(a_sw_hits_0(id_128, ((begin_0 - u32(1)) & (u32(1))), m_42), m_42);
        }
        m_42 = m_42 + u32(256);
    }
    var _S1855 : bool = lane_4 == u32(0);
    if(_S1855)
    {
        atomicStore(&(g_sw_stuck_0), u32(0));
        atomicStore(&(g_sw_stuck_too_0), u32(0));
        atomicStore(&(g_sw_strayed_0), u32(0));
    }
    var _S1856 : bool = lane_4 < u32(32);
    if(_S1856)
    {
        atomicStore(&(g_sw_need_0[lane_4]), u32(0));
    }
    var _S1857 : bool = begin_0 == u32(0);
    var i_90 : u32;
    var other_7 : u32;
    var step_12 : u32;
    var tile_1 : u32;
    var n_36 : u32;
    var held_5 : u32;
    if(_S1857)
    {
        var many_2 : u32 = a_38.pieces_1 / u32(32) + u32(1);
        var mine_2 : u32 = (many_2 + u32(256) - u32(1)) / u32(256);
        var _S1858 : u32 = lane_4 * mine_2;
        others_2 = _S1858;
        i_90 = u32(0);
        loop
        {
            var _S1859 : u32 = min((lane_4 + u32(1)) * mine_2, many_2);
            _S1822 = _S1859;
            if(others_2 < _S1859)
            {
            }
            else
            {
                break;
            }
            var bits_1 : u32 = atomicLoad(&(atom_0[a_sw_seen_0(id_128, u32(32) * others_2)]));
            g_sw_pull_0[others_2][i32(0)] = bits_1;
            var found_2 : u32 = i_90 + countOneBits(bits_1);
            others_2 = others_2 + u32(1);
            i_90 = found_2;
        }
        g_sw_list_0[lane_4] = i_90;
        workgroupBarrier();
        other_7 = u32(0);
        step_12 = u32(0);
        loop
        {
            if(other_7 < lane_4)
            {
            }
            else
            {
                break;
            }
            var before_8 : u32 = step_12 + g_sw_list_0[other_7];
            other_7 = other_7 + u32(1);
            step_12 = before_8;
        }
        others_2 = _S1858;
        loop
        {
            if(others_2 < _S1822)
            {
            }
            else
            {
                break;
            }
            var _S1860 : u32 = g_sw_pull_0[others_2].x;
            g_sw_pull_0[others_2][i32(1)] = step_12;
            tile_1 = _S1860;
            loop
            {
                if(tile_1 != u32(0))
                {
                }
                else
                {
                    break;
                }
                var _S1861 : u32 = step_12 + u32(1);
                atomicStore(&(atom_0[a_sw_other_0(_S1835 + step_12)]), u32(32) * others_2 + firstbitlow_0(tile_1));
                tile_1 = (tile_1 & ((tile_1 - u32(1))));
                step_12 = _S1861;
            }
            others_2 = others_2 + u32(1);
        }
        if(lane_4 == u32(255))
        {
            atomicStore(&(g_sw_stuck_0), step_12);
        }
        other_7 = u32(0);
        loop
        {
            if(other_7 < lane_4)
            {
                still_1 = lane_4 < (k_151.count_8);
            }
            else
            {
                still_1 = false;
            }
            if(still_1)
            {
            }
            else
            {
                break;
            }
            var tie_1 : u32 = tie_0 + g_sw_from_0[other_7];
            other_7 = other_7 + u32(1);
            tie_0 = tie_1;
        }
        workgroupBarrier();
        if(lane_4 < (k_151.count_8))
        {
            atomicStore(&(atom_0[a_sw_ties_0(k_151.first_14 + lane_4)]), (ties_0 | (((tie_0 << (u32(16)))))));
            g_sw_from_0[lane_4] = tie_0 - first_side_1;
        }
        workgroupBarrier();
        tile_1 = lane_4;
        loop
        {
            if(tile_1 < (joints_0 + _S1838))
            {
            }
            else
            {
                break;
            }
            var joint_2 : bool = tile_1 < joints_0;
            if(joint_2)
            {
                n_36 = _S1835 + tile_1;
            }
            else
            {
                n_36 = _S1837 - (tile_1 - joints_0);
            }
            var e_28 : u32 = atomicLoad(&(atom_0[a_sw_list_0(n_36)]));
            var o_29 : u32 = sw_side_0(e_28);
            var tag_2 : u32 = (bitcast<u32>((sw_0[o_29].w)));
            var own_5 : u32 = (bitcast<u32>((sw_0[o_29 + u32(11)].w)));
            var other_8 : u32 = (tag_2 & (u32(268435455)));
            var _S1862 : u32 = sw_end_of_0(k_151, own_5, strikers_4);
            var _S1863 : u32 = sw_end_of_0(k_151, other_8, strikers_4);
            var is_a_1 : bool = ((tag_2 & (u32(2147483648)))) != u32(0);
            var at_known_0 : u32 = known_0 + u32(2) * n_36;
            if(!joint_2)
            {
                sw_0[at_known_0] = vec4<f32>(0.0f, 0.0f, 0.0f, -1.0f);
                if(is_a_1)
                {
                    first_side_1 = _S1862;
                }
                else
                {
                    first_side_1 = _S1863;
                }
                var _S1864 : f32 = (bitcast<f32>((first_side_1)));
                if(is_a_1)
                {
                    m_42 = _S1863;
                }
                else
                {
                    m_42 = _S1862;
                }
                var _S1865 : f32 = (bitcast<f32>((m_42)));
                if(((tag_2 & (u32(1610612736)))) == u32(1610612736))
                {
                    others_2 = u32(2147483648);
                }
                else
                {
                    others_2 = u32(0);
                }
                sw_0[at_known_0 + u32(1)] = vec4<f32>(0.0f, _S1864, _S1865, (bitcast<f32>(((e_28 | (others_2))))));
                tile_1 = tile_1 + u32(256);
                continue;
            }
            var twin_2 : u32 = sw_twin_0(o_29, tag_2);
            var to_9 : u32 = g_sw_from_0[own_5 - k_151.first_14] + e_28;
            if(twin_2 != u32(0))
            {
                held_5 = g_sw_from_0[other_8 - k_151.first_14] + (twin_2 - u32(1));
            }
            else
            {
                held_5 = u32(1073741824);
            }
            if(is_a_1)
            {
                first_side_1 = _S1862;
            }
            else
            {
                first_side_1 = _S1863;
            }
            if(is_a_1)
            {
                m_42 = _S1863;
            }
            else
            {
                m_42 = _S1862;
            }
            sw_0[at_known_0] = (bitcast<vec4<f32>>((vec4<u32>(e_28, first_side_1, m_42, u32(0)))));
            if(is_a_1)
            {
                others_2 = to_9;
            }
            else
            {
                others_2 = held_5;
            }
            if(is_a_1)
            {
                i_90 = held_5;
            }
            else
            {
                i_90 = to_9;
            }
            sw_0[at_known_0 + u32(1)] = (bitcast<vec4<f32>>((vec4<u32>(others_2, i_90, u32(0), u32(0)))));
            tile_1 = tile_1 + u32(256);
        }
        device_group_barrier_0();
        var _S1866 : u32 = atomicLoad(&(g_sw_stuck_0));
        var others_3 : u32 = group_uniform_0(_S1866, lane_4);
        workgroupBarrier();
        if(_S1855)
        {
            atomicStore(&(atom_0[_S1831]), others_3);
            atomicStore(&(g_sw_stuck_0), u32(0));
        }
        others_2 = others_3;
    }
    else
    {
        others_2 = _S1839;
    }
    var _S1867 : u32 = k_151.count_8 + strikers_4;
    i_90 = lane_4;
    other_7 = u32(0);
    still_1 = true;
    loop
    {
        if(i_90 < others_2)
        {
        }
        else
        {
            break;
        }
        var j_57 : u32 = atomicLoad(&(atom_0[a_sw_other_0(_S1835 + i_90)]));
        var stands_0 : bool = (load_fixed_0(sw_piece_0(j_57)).w) == 0.0f;
        if(i_90 == lane_4)
        {
            other_7 = j_57;
            still_1 = stands_0;
        }
        if(begin_0 != u32(0))
        {
            _S1823 = true;
        }
        else
        {
            _S1823 = stands_0;
        }
        if(_S1823)
        {
            i_90 = i_90 + u32(256);
            continue;
        }
        step_12 = u32(256);
        tile_1 = u32(0);
        loop
        {
            if(step_12 != u32(0))
            {
            }
            else
            {
                break;
            }
            var _S1868 : u32 = tile_1 + step_12;
            if(_S1868 < (a_38.tiles_1))
            {
                var _S1869 : u32 = atomicLoad(&(atom_0[a_sw_tile_0(_S1868) + u32(7)]));
                beside_0 = ((_S1869 >> (u32(8)))) <= j_57;
            }
            else
            {
                beside_0 = false;
            }
            if(beside_0)
            {
                tile_1 = _S1868;
            }
            step_12 = step_12 / u32(2);
        }
        var _S1870 : u32 = atomicOr(&(g_sw_need_0[(tile_1 >> (u32(5)))]), (u32(1) << (((tile_1 & (u32(31)))))));
        i_90 = i_90 + u32(256);
    }
    var back_2 : u32 = u32(255) - lane_4;
    var _S1871 : u32 = strikers_4 * a_38.tiles_1;
    if(back_2 < _S1871)
    {
        var _S1872 : u32 = back_2 % a_38.tiles_1;
        _S1823 = _S1872 != id_128;
    }
    else
    {
        _S1823 = false;
    }
    if(_S1823)
    {
        var _S1873 : u32 = back_2 % a_38.tiles_1;
        var _S1874 : u32 = atomicLoad(&(atom_0[a_sw_tile_0(_S1873) + u32(7)]));
        _S1823 = (_S1874 % u32(2)) != u32(0);
    }
    else
    {
        _S1823 = false;
    }
    var after_0 : u32 = ((lane_4 - (((k_151.count_8 + u32(31)) & (u32(4294967264))))) & (u32(255)));
    var _S1875 : vec2<u32> = vec2<u32>(u32(1073741824));
    var _S1876 : bool = after_0 < joints_0;
    var hist_4 : vec4<f32>;
    var slip_4 : vec4<f32>;
    var ends_1 : vec4<u32>;
    var tos_0 : vec2<u32>;
    if(_S1876)
    {
        var _S1877 : u32 = known_0 + u32(2) * (_S1835 + after_0);
        var ends_2 : vec4<u32> = (bitcast<vec4<u32>>((sw_0[_S1877])));
        var _S1878 : vec2<u32> = (bitcast<vec4<u32>>((sw_0[_S1877 + u32(1)]))).xy;
        var _S1879 : u32 = sw_side_0(ends_2.x);
        ends_1 = ends_2;
        hist_4 = sw_0[_S1879 + u32(9)];
        slip_4 = sw_0[_S1879 + u32(10)];
        tos_0 = _S1878;
    }
    else
    {
        ends_1 = _S1842;
        hist_4 = _S1841;
        slip_4 = _S1841;
        tos_0 = _S1875;
    }
    device_group_barrier_0();
    var next_6 : u32 = (lane_4 + u32(128)) % u32(256);
    if(next_6 < (a_38.tiles_1))
    {
        if(_S1857)
        {
            var _S1880 : u32 = atomicLoad(&(g_sw_need_0[(next_6 >> (u32(5)))]));
            first_side_1 = _S1880;
        }
        else
        {
            var _S1881 : u32 = atomicLoad(&(atom_0[a_sw_seen_0(id_128, next_6)]));
            first_side_1 = _S1881;
        }
        beside_0 = ((((first_side_1 >> (((next_6 & (u32(31))))))) & (u32(1)))) != u32(0);
    }
    else
    {
        beside_0 = false;
    }
    var _S1882 : bool;
    if(_S1857)
    {
        _S1882 = (u32(32) * lane_4) < (a_38.tiles_1);
    }
    else
    {
        _S1882 = false;
    }
    if(_S1882)
    {
        var _S1883 : u32 = atomicLoad(&(g_sw_need_0[lane_4]));
        atomicStore(&(atom_0[a_sw_seen_0(id_128, u32(32) * lane_4)]), _S1883);
    }
    if(lane_4 < (k_151.count_8))
    {
        sw_sum_none_0(lane_4);
    }
    device_group_barrier_0();
    var _S1884 : vec3<f32> = vec3<f32>(p5_0.x) * vec3<f32>(params_0.gx_0, params_0.gy_0, params_0.gz_0);
    var _S1885 : bool = (params_0.sw_film_0) != u32(0);
    var _S1886 : SwHots_0 = SwHots_x24init_0(u32(0), u32(0), u32(0), u32(0), u32(0));
    var hot_4 : SwHot_0 = SwHot_x24init_0(SwPair_x24init_0(_S1843, 0.0f, 0.0f, u32(0), u32(0), u32(0)), u32(0), false, false, _S1840, u32(0), u32(0), u32(0));
    step_12 = after_0;
    var hots_0 : SwHots_0 = _S1886;
    tile_1 = u32(4294967295);
    loop
    {
        if((k_151.s_68) < (a_38.limit_0))
        {
            _S1882 = (k_151.t_37 + a_38.h_25) <= (a_38.end_15);
        }
        else
        {
            _S1882 = false;
        }
        if(_S1882)
        {
        }
        else
        {
            break;
        }
        var _S1887 : bool = (a_38.tiles_1) > u32(1);
        var _S1888 : bool;
        var _S1889 : bool;
        var look_2 : bool;
        var counts_0 : bool;
        if(_S1887)
        {
            if(_S1855)
            {
                _S1888 = (k_151.s_68) != begin_0;
            }
            else
            {
                _S1888 = false;
            }
            if(_S1888)
            {
                sw_tell_strayed_0(k_151);
            }
            i_90 = lane_4;
            loop
            {
                if((k_151.s_68) != begin_0)
                {
                    _S1889 = i_90 < others_2;
                }
                else
                {
                    _S1889 = false;
                }
                if(_S1889)
                {
                }
                else
                {
                    break;
                }
                var _S1890 : bool = sw_needed_0(i_90);
                if(!_S1890)
                {
                    i_90 = i_90 + u32(256);
                    continue;
                }
                if(i_90 != lane_4)
                {
                    var j_58 : u32 = atomicLoad(&(atom_0[k_151.others_0 + i_90]));
                    look_2 = (load_fixed_0(sw_piece_0(j_58)).w) == 0.0f;
                    n_36 = j_58;
                }
                else
                {
                    look_2 = still_1;
                    n_36 = other_7;
                }
                if(look_2)
                {
                    i_90 = i_90 + u32(256);
                    continue;
                }
                var m_43 : SwMotion_0;
                var stray_3 : vec2<f32>;
                var _S1891 : bool = sw_take_motion_0(a_sw_out_at_0(k_151, n_36, ((k_151.s_68) & (u32(1)))), sw_parity_0(k_151.s_68), a_38.patience_2, k_151.t_37, &(m_43), &(stray_3));
                if(!_S1891)
                {
                    atomicStore(&(g_sw_stuck_0), u32(1));
                }
                var _S1892 : u32 = sw_needed_before_0(i_90);
                sw_keep_other_0(k_151, _S1867 + _S1892, m_43);
                i_90 = i_90 + u32(256);
            }
            n_36 = next_6;
            loop
            {
                if(n_36 < (a_38.tiles_1))
                {
                }
                else
                {
                    break;
                }
                if(n_36 == next_6)
                {
                    look_2 = beside_0;
                }
                else
                {
                    var _S1893 : u32 = atomicLoad(&(atom_0[a_sw_seen_0(id_128, n_36)]));
                    look_2 = ((((_S1893 >> (((n_36 & (u32(31))))))) & (u32(1)))) != u32(0);
                }
                if(!look_2)
                {
                    n_36 = n_36 + u32(256);
                    continue;
                }
                var from_13 : u32 = k_151.tiles_0 + u32(10) * n_36 + u32(8) + (((k_151.s_68) & (u32(1))));
                var _S1894 : bool = sw_await_0(from_13, u32(1), sw_parity_0(k_151.s_68), a_38.patience_2);
                if(!_S1894)
                {
                    atomicStore(&(g_sw_stuck_0), u32(1));
                }
                var _S1895 : u32 = atomicOr(&(atom_0[from_13]), u32(0));
                if(((_S1895 & (u32(1)))) != u32(0))
                {
                    var _S1896 : u32 = atomicOr(&(g_sw_strayed_0), u32(2));
                }
                n_36 = n_36 + u32(256);
            }
            held_5 = back_2;
            loop
            {
                if((k_151.s_68) != u32(0))
                {
                    look_2 = held_5 < _S1871;
                }
                else
                {
                    look_2 = false;
                }
                if(look_2)
                {
                }
                else
                {
                    break;
                }
                var t_45 : u32 = held_5 % a_38.tiles_1;
                if(held_5 == back_2)
                {
                    counts_0 = _S1823;
                }
                else
                {
                    if(t_45 != id_128)
                    {
                        var _S1897 : u32 = atomicLoad(&(atom_0[k_151.tiles_0 + u32(10) * t_45 + u32(7)]));
                        counts_0 = (_S1897 % u32(2)) != u32(0);
                    }
                    else
                    {
                        counts_0 = false;
                    }
                }
                if(!counts_0)
                {
                    held_5 = held_5 + u32(256);
                    continue;
                }
                var _S1898 : SwTile_0 = k_151;
                var _S1899 : u32 = ((k_151.s_68 - u32(1)) & (u32(1)));
                var _S1900 : u32 = held_5 / a_38.tiles_1;
                var from_14 : u32 = a_sw_hits_at_0(_S1898, t_45, _S1899, _S1900);
                var _S1901 : bool = sw_await_0(from_14, u32(7), sw_parity_0(k_151.s_68 - u32(1)), a_38.patience_2);
                if(_S1901)
                {
                    var _S1902 : u32 = held_5 / a_38.tiles_1;
                    sw_take_hits_0(from_14, _S1902);
                }
                else
                {
                    atomicStore(&(g_sw_stuck_0), u32(1));
                }
                held_5 = held_5 + u32(256);
            }
            device_group_barrier_0();
        }
        if((k_151.s_68) <= u32(1))
        {
            _S1888 = true;
        }
        else
        {
            _S1888 = (k_151.s_68) == begin_0;
        }
        if(_S1888)
        {
            _S1889 = true;
        }
        else
        {
            _S1889 = (k_151.s_68 % u32(8)) == u32(0);
        }
        if(_S1889)
        {
            look_2 = true;
        }
        else
        {
            var _S1903 : u32 = atomicLoad(&(g_sw_strayed_0));
            look_2 = _S1903 != u32(0);
        }
        var _S1904 : u32 = atomicLoad(&(g_sw_stuck_0));
        if(look_2)
        {
            first_side_1 = u32(2);
        }
        else
        {
            first_side_1 = u32(0);
        }
        var what_0 : u32 = group_uniform_0((_S1904 | (first_side_1)), lane_4);
        if(((what_0 & (u32(1)))) != u32(0))
        {
            break;
        }
        var _S1905 : bool = what_0 != u32(0);
        var hot_is_0 : u32;
        var n_37 : u32;
        var hot_is_1 : u32;
        var _S1906 : bool;
        var tos_1 : vec2<u32>;
        if(_S1905)
        {
            if(_S1856)
            {
                atomicStore(&(g_sw_need_0[lane_4]), u32(0));
            }
            if(lane_4 < u32(3))
            {
                atomicStore(&(g_sw_hot_0[lane_4]), u32(0));
            }
            var _S1907 : f32 = f32(u32(8) - k_151.s_68 % u32(8)) * a_38.h_25;
            i_90 = lane_4;
            loop
            {
                if(i_90 < others_2)
                {
                }
                else
                {
                    break;
                }
                if(i_90 == lane_4)
                {
                    n_36 = other_7;
                }
                else
                {
                    var _S1908 : u32 = atomicLoad(&(atom_0[k_151.others_0 + i_90]));
                    n_36 = _S1908;
                }
                var m_44 : SwMotion_0;
                var stray_4 : vec2<f32> = _S1840;
                var _S1909 : u32 = sw_piece_0(n_36);
                if((load_fixed_0(_S1909).w) == 0.0f)
                {
                    m_44 = sw_motion_0(_S1909 + u32(6));
                }
                else
                {
                    var _S1910 : bool = sw_take_motion_0(a_sw_out_at_0(k_151, n_36, ((k_151.s_68) & (u32(1)))), sw_parity_0(k_151.s_68), a_38.patience_2, k_151.t_37, &(m_44), &(stray_4));
                    if(!_S1910)
                    {
                        atomicStore(&(g_sw_stuck_too_0), u32(1));
                    }
                }
                sw_keep_ahead_0(k_151, _S1867 + i_90, sw_ahead_1(m_44, stray_4, _S1907));
                i_90 = i_90 + u32(256);
            }
            device_group_barrier_0();
            var _S1911 : u32 = atomicLoad(&(g_sw_stuck_too_0));
            var _S1912 : u32 = group_uniform_0(_S1911, lane_4);
            if(_S1912 != u32(0))
            {
                break;
            }
            n_36 = lane_4;
            loop
            {
                var _S1913 : bool = n_36 < _S1838;
                if(_S1913)
                {
                }
                else
                {
                    break;
                }
                var x_51 : array<vec4<f32>, i32(4)>;
                var y_15 : array<vec4<f32>, i32(4)>;
                var u_27 : array<SwAhead_0, i32(4)>;
                var v_44 : array<SwAhead_0, i32(4)>;
                var _S1914 : u32 = _S1838 - u32(1);
                var at_82 : u32 = known_0 + u32(2) * (_S1837 - min(n_36, _S1914));
                x_51[u32(0)] = sw_0[at_82];
                y_15[u32(0)] = sw_0[at_82 + u32(1)];
                var _S1915 : u32 = n_36 + u32(256);
                var at_83 : u32 = known_0 + u32(2) * (_S1837 - min(_S1915, _S1914));
                x_51[u32(1)] = sw_0[at_83];
                y_15[u32(1)] = sw_0[at_83 + u32(1)];
                var _S1916 : u32 = n_36 + u32(512);
                var at_84 : u32 = known_0 + u32(2) * (_S1837 - min(_S1916, _S1914));
                x_51[u32(2)] = sw_0[at_84];
                y_15[u32(2)] = sw_0[at_84 + u32(1)];
                var _S1917 : u32 = n_36 + u32(768);
                var at_85 : u32 = known_0 + u32(2) * (_S1837 - min(_S1917, _S1914));
                x_51[u32(3)] = sw_0[at_85];
                y_15[u32(3)] = sw_0[at_85 + u32(1)];
                u_27[u32(0)] = sw_end_ahead_0(k_151, (bitcast<u32>((sw_0[at_82 + u32(1)].y))), _S1907);
                v_44[u32(0)] = sw_end_ahead_0(k_151, (bitcast<u32>((sw_0[at_82 + u32(1)].z))), _S1907);
                u_27[u32(1)] = sw_end_ahead_0(k_151, (bitcast<u32>((sw_0[at_83 + u32(1)].y))), _S1907);
                v_44[u32(1)] = sw_end_ahead_0(k_151, (bitcast<u32>((sw_0[at_83 + u32(1)].z))), _S1907);
                u_27[u32(2)] = sw_end_ahead_0(k_151, (bitcast<u32>((sw_0[at_84 + u32(1)].y))), _S1907);
                v_44[u32(2)] = sw_end_ahead_0(k_151, (bitcast<u32>((sw_0[at_84 + u32(1)].z))), _S1907);
                u_27[u32(3)] = sw_end_ahead_0(k_151, (bitcast<u32>((sw_0[at_85 + u32(1)].y))), _S1907);
                v_44[u32(3)] = sw_end_ahead_0(k_151, (bitcast<u32>((sw_0[at_85 + u32(1)].z))), _S1907);
                if(_S1913)
                {
                    counts_0 = !sw_stays_clear_0(sw_pair_of_0(x_51[u32(0)], y_15[u32(0)]), u_27[u32(0)], v_44[u32(0)], _S1907);
                }
                else
                {
                    counts_0 = false;
                }
                if(counts_0)
                {
                    sw_heat_0(n_36, (((bitcast<u32>((y_15[u32(0)].w))) & (u32(2147483648)))) != u32(0), (x_51[u32(0)].w) <= 0.0f, _S1835 + joints_0, _S1837);
                }
                if(_S1915 < _S1838)
                {
                    _S1906 = !sw_stays_clear_0(sw_pair_of_0(x_51[u32(1)], y_15[u32(1)]), u_27[u32(1)], v_44[u32(1)], _S1907);
                }
                else
                {
                    _S1906 = false;
                }
                if(_S1906)
                {
                    sw_heat_0(_S1915, (((bitcast<u32>((y_15[u32(1)].w))) & (u32(2147483648)))) != u32(0), (x_51[u32(1)].w) <= 0.0f, _S1835 + joints_0, _S1837);
                }
                var _S1918 : bool;
                if(_S1916 < _S1838)
                {
                    _S1918 = !sw_stays_clear_0(sw_pair_of_0(x_51[u32(2)], y_15[u32(2)]), u_27[u32(2)], v_44[u32(2)], _S1907);
                }
                else
                {
                    _S1918 = false;
                }
                if(_S1918)
                {
                    sw_heat_0(_S1916, (((bitcast<u32>((y_15[u32(2)].w))) & (u32(2147483648)))) != u32(0), (x_51[u32(2)].w) <= 0.0f, _S1835 + joints_0, _S1837);
                }
                var _S1919 : bool;
                if(_S1917 < _S1838)
                {
                    _S1919 = !sw_stays_clear_0(sw_pair_of_0(x_51[u32(3)], y_15[u32(3)]), u_27[u32(3)], v_44[u32(3)], _S1907);
                }
                else
                {
                    _S1919 = false;
                }
                if(_S1919)
                {
                    sw_heat_0(_S1917, (((bitcast<u32>((y_15[u32(3)].w))) & (u32(2147483648)))) != u32(0), (x_51[u32(3)].w) <= 0.0f, _S1835 + joints_0, _S1837);
                }
                n_36 = n_36 + u32(1024);
            }
            device_group_barrier_0();
            var _S1920 : SwHots_0 = sw_hots_0();
            held_5 = back_2;
            hot_is_0 = u32(4294967295);
            loop
            {
                if(held_5 < (_S1920.end_6))
                {
                }
                else
                {
                    break;
                }
                var part_4 : u32;
                var parts_5 : u32;
                var pair_2 : u32 = sw_hot_pair_0(_S1920, held_5, _S1835 + joints_0, _S1837, &(part_4), &(parts_5));
                if(pair_2 == u32(4294967295))
                {
                    held_5 = held_5 + u32(256);
                    continue;
                }
                var one_0 : SwHot_0 = sw_hot_at_0(known_0 + u32(2) * (_S1837 - pair_2), part_4, parts_5);
                sw_need_0(one_0.pair_0.a_29, _S1867);
                sw_need_0(one_0.pair_0.b_118, _S1867);
                one_0.ahead_1 = sw_hot_ahead_0(k_151, one_0.pair_0, _S1907);
                if(held_5 != back_2)
                {
                    counts_0 = one_0.points_0;
                }
                else
                {
                    counts_0 = false;
                }
                if(counts_0)
                {
                    var _S1921 : vec2<f32> = one_0.ahead_1;
                    sw_0[sw_side_at_0(k_151, one_0.pair_0.side_17) + u32(2)].y = _S1921.x;
                    sw_0[sw_side_at_0(k_151, one_0.pair_0.side_17) + u32(2)].z = _S1921.y;
                }
                if(held_5 == back_2)
                {
                    hot_4 = one_0;
                    n_37 = held_5;
                }
                else
                {
                    n_37 = hot_is_0;
                }
                hot_is_0 = n_37;
                held_5 = held_5 + u32(256);
            }
            n_37 = after_0;
            loop
            {
                if(n_37 < joints_0)
                {
                }
                else
                {
                    break;
                }
                if(n_37 == step_12)
                {
                    tos_1 = ends_1.yz;
                }
                else
                {
                    tos_1 = (bitcast<vec2<u32>>((sw_0[known_0 + u32(2) * (_S1835 + n_37)].yz)));
                }
                sw_need_0(tos_1.x, _S1867);
                sw_need_0(tos_1.y, _S1867);
                n_37 = n_37 + u32(256);
            }
            device_group_barrier_0();
            w_36 = u32(0);
            hot_is_1 = u32(0);
            loop
            {
                if(w_36 < (min(lane_4, (others_2 + u32(31)) / u32(32))))
                {
                    counts_0 = lane_4 <= u32(32);
                }
                else
                {
                    counts_0 = false;
                }
                if(counts_0)
                {
                }
                else
                {
                    break;
                }
                var _S1922 : u32 = atomicLoad(&(g_sw_need_0[w_36]));
                var needs_0 : u32 = hot_is_1 + countOneBits(_S1922);
                w_36 = w_36 + u32(1);
                hot_is_1 = needs_0;
            }
            if(lane_4 <= u32(32))
            {
                g_sw_need_before_0[lane_4] = hot_is_1;
            }
            workgroupBarrier();
            if(hot_is_0 != u32(4294967295))
            {
                var _S1923 : u32 = sw_end_placed_0(hot_4.pair_0.a_29, _S1867);
                hot_4.pair_0.a_29 = _S1923;
                var _S1924 : u32 = sw_end_placed_0(hot_4.pair_0.b_118, _S1867);
                hot_4.pair_0.b_118 = _S1924;
            }
            var i_91 : u32 = lane_4;
            loop
            {
                if(i_91 < others_2)
                {
                }
                else
                {
                    break;
                }
                var _S1925 : bool = sw_needed_0(i_91);
                if(!_S1925)
                {
                    i_91 = i_91 + u32(256);
                    continue;
                }
                var j_59 : u32;
                if(i_91 == lane_4)
                {
                    j_59 = other_7;
                }
                else
                {
                    var _S1926 : u32 = atomicLoad(&(atom_0[k_151.others_0 + i_91]));
                    j_59 = _S1926;
                }
                var m_45 : SwMotion_0;
                var stray_5 : vec2<f32>;
                var _S1927 : u32 = sw_piece_0(j_59);
                if((load_fixed_0(_S1927).w) == 0.0f)
                {
                    m_45 = sw_motion_0(_S1927 + u32(6));
                }
                else
                {
                    var _S1928 : bool = sw_take_motion_0(a_sw_out_at_0(k_151, j_59, ((k_151.s_68) & (u32(1)))), sw_parity_0(k_151.s_68), u32(1), k_151.t_37, &(m_45), &(stray_5));
                }
                var _S1929 : u32 = sw_needed_before_0(i_91);
                sw_keep_other_0(k_151, _S1867 + _S1929, m_45);
                i_91 = i_91 + u32(256);
            }
            hots_0 = _S1920;
        }
        else
        {
            hot_is_0 = tile_1;
        }
        m_42 = back_2;
        loop
        {
            if(m_42 < strikers_4)
            {
            }
            else
            {
                break;
            }
            var dv_6 : vec3<f32>;
            var dw_3 : vec3<f32>;
            sw_struck_0(m_42, &(dv_6), &(dw_3));
            var c_53 : SwMotion_0 = sw_carried_0(sw_striker_now_0(k_151.count_8 + m_42), dv_6, dw_3, a_38.h_25);
            sw_keep_0(k_151.count_8 + m_42, c_53, c_53.t_26);
            w_36 = u32(0);
            loop
            {
                if(w_36 < u32(6))
                {
                }
                else
                {
                    break;
                }
                atomicStore(&(g_sw_acc_0[u32(6) * m_42 + w_36]), u32(0));
                w_36 = w_36 + u32(1);
            }
            if(id_128 == u32(0))
            {
                sw_pass_0(sw_mover_0(m_42) + u32(12), c_53, c_53.t_26 - a_38.h_25, a_38.pass_1);
            }
            m_42 = m_42 + u32(256);
        }
        device_group_barrier_0();
        if(_S1855)
        {
            atomicStore(&(g_sw_strayed_0), u32(0));
        }
        var deepest_0 : f32;
        var pushed_0 : vec3<f32>;
        var pushed_1 : vec3<f32>;
        var turns_0 : vec3<f32>;
        if(lane_4 < (k_151.count_8))
        {
            var _S1930 : SwPiece_0 = sw_piece_of_0(at_81);
            var _S1931 : SwMotion_0 = sw_kept_0(lane_4, k_151.t_37);
            w_36 = u32(0);
            deepest_0 = 0.0f;
            pushed_0 = _S1843;
            var turns_1 : vec3<f32> = _S1843;
            loop
            {
                if(w_36 < u32(4))
                {
                }
                else
                {
                    break;
                }
                n_36 = shapes_0[w_36];
                pushed_1 = pushed_0;
                turns_0 = turns_1;
                loop
                {
                    if(n_36 != u32(0))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var shape_5 : SwShape_0 = sw_shape_of_0(u32(32) * w_36 + firstbitlow_0(n_36));
                    var s_78 : SwMotion_0 = sw_striker_now_0(k_151.count_8 + shape_5.mover_4);
                    var f_33 : vec3<f32>;
                    var on_p_0 : vec3<f32>;
                    var on_m_0 : vec3<f32>;
                    var depth_10 : f32;
                    var pressed_0 : bool = sw_press_0(_S1930, _S1931, shape_5, s_78, a_38.h_25, slack_4, &(f_33), &(on_p_0), &(on_m_0), &(depth_10));
                    var _S1932 : f32 = max(deepest_0, depth_10);
                    if(!pressed_0)
                    {
                        n_36 = (n_36 & ((n_36 - u32(1))));
                        deepest_0 = _S1932;
                        continue;
                    }
                    var pushed_2 : vec3<f32> = pushed_1 + f_33;
                    var turns_2 : vec3<f32> = turns_0 + on_p_0;
                    var _S1933 : u32 = u32(6) * shape_5.mover_4;
                    sw_react_0(_S1933, (vec3<f32>(0) - f_33) * vec3<f32>((a_38.h_25 * shape_5.striker_0.inv_mass_17)), 4.194304e+06f);
                    sw_react_0(_S1933 + u32(3), (vec3<f32>(0) - sw_spin_0(shape_5.striker_0.own_2, shape_5.striker_0.inv_inertia_3, s_78.q_53, on_m_0)) * vec3<f32>(a_38.h_25), 1.048576e+06f);
                    pushed_1 = pushed_2;
                    turns_0 = turns_2;
                    n_36 = (n_36 & ((n_36 - u32(1))));
                    deepest_0 = _S1932;
                }
                w_36 = w_36 + u32(1);
                pushed_0 = pushed_1;
                turns_1 = turns_0;
            }
            pushed_1 = pushed_0;
            turns_0 = turns_1;
        }
        else
        {
            deepest_0 = 0.0f;
            pushed_1 = _S1843;
            turns_0 = _S1843;
        }
        n_36 = after_0;
        held_5 = step_12;
        var ends_3 : vec4<u32> = ends_1;
        var hist_5 : vec4<f32> = hist_4;
        var slip_5 : vec4<f32> = slip_4;
        tos_1 = tos_0;
        loop
        {
            if(n_36 < joints_0)
            {
            }
            else
            {
                break;
            }
            var hist_6 : vec4<f32>;
            var slip_6 : vec4<f32>;
            if(n_36 != held_5)
            {
                sw_joint_keep_0(sw_side_at_0(k_151, ends_3.x), hist_5, slip_5);
                var _S1934 : u32 = known_0 + u32(2) * (_S1835 + n_36);
                var ends_4 : vec4<u32> = (bitcast<vec4<u32>>((sw_0[_S1934])));
                var _S1935 : vec2<u32> = (bitcast<vec4<u32>>((sw_0[_S1934 + u32(1)]))).xy;
                var _S1936 : u32 = ends_4.x;
                ends_3 = ends_4;
                hist_6 = sw_0[sw_side_at_0(k_151, _S1936) + u32(9)];
                slip_6 = sw_0[sw_side_at_0(k_151, _S1936) + u32(10)];
                tos_1 = _S1935;
                held_5 = n_36;
            }
            else
            {
                hist_6 = hist_5;
                slip_6 = slip_5;
            }
            var _S1937 : u32 = ends_3.x;
            var joint_3 : SwJoint_0 = sw_joint_with_0(sw_side_at_0(k_151, _S1937), hist_6, slip_6);
            var _S1938 : u32 = ends_3.y;
            var _S1939 : u32 = sw_end_placed_0(_S1938, _S1867);
            var _S1940 : SwMotion_0 = sw_end_now_0(k_151, _S1939);
            var _S1941 : u32 = ends_3.z;
            var _S1942 : u32 = sw_end_placed_0(_S1941, _S1867);
            var f_34 : vec3<f32>;
            var c_54 : vec3<f32>;
            var from_a_4 : vec3<f32>;
            var from_b_4 : vec3<f32>;
            sw_pull_0(&(joint_3), _S1940, sw_end_now_0(k_151, _S1942), a_38.h_25, &(f_34), &(c_54), &(from_a_4), &(from_b_4));
            var _S1943 : vec4<f32> = joint_3.hist_1;
            var _S1944 : vec4<f32> = joint_3.slip_1;
            sw_tie_pulls_0(k_151, tos_1.x, _S1938, f_34, c_54 + cross(from_a_4, f_34));
            sw_tie_pulls_0(k_151, tos_1.y, _S1941, (vec3<f32>(0) - f_34), (vec3<f32>(0) - (c_54 + cross(from_b_4, f_34))));
            if(_S1885)
            {
                var _S1945 : u32 = sw_side_at_0(k_151, _S1937) + u32(11);
                if((((bitcast<u32>((joint_3.r0_1.w))) & (u32(2147483648)))) != u32(0))
                {
                    pushed_0 = f_34;
                }
                else
                {
                    pushed_0 = (vec3<f32>(0) - f_34);
                }
                var _S1946 : vec3<f32> = pushed_0;
                sw_0[_S1945].x = _S1946.x;
                sw_0[_S1945].y = _S1946.y;
                sw_0[_S1945].z = _S1946.z;
            }
            n_36 = n_36 + u32(256);
            hist_5 = _S1943;
            slip_5 = _S1944;
        }
        n_37 = back_2;
        w_36 = hot_is_0;
        loop
        {
            if(n_37 < (hots_0.end_6))
            {
            }
            else
            {
                break;
            }
            if(n_37 != w_36)
            {
                var part_5 : u32;
                var parts_6 : u32;
                var pair_3 : u32 = sw_hot_pair_0(hots_0, n_37, _S1835 + joints_0, _S1837, &(part_5), &(parts_6));
                if(pair_3 == u32(4294967295))
                {
                    n_37 = n_37 + u32(256);
                    continue;
                }
                hot_4 = sw_hot_at_0(known_0 + u32(2) * (_S1837 - pair_3), part_5, parts_6);
                if(hot_4.points_0)
                {
                    hot_4.fresh_0 = _S1905;
                    hot_4.set_0 = (bitcast<u32>((sw_0[sw_side_at_0(k_151, hot_4.pair_0.side_17) + u32(2)].x)));
                    hot_4.ahead_1 = sw_0[sw_side_at_0(k_151, hot_4.pair_0.side_17) + u32(2)].yz;
                }
                var _S1947 : u32 = sw_end_placed_0(hot_4.pair_0.a_29, _S1867);
                hot_4.pair_0.a_29 = _S1947;
                var _S1948 : u32 = sw_end_placed_0(hot_4.pair_0.b_118, _S1867);
                hot_4.pair_0.b_118 = _S1948;
                hot_is_1 = n_37;
            }
            else
            {
                hot_is_1 = w_36;
            }
            sw_hot_now_0(k_151, &(hot_4), a_38.h_25);
            w_36 = hot_is_1;
            n_37 = n_37 + u32(256);
        }
        device_group_barrier_0();
        if(lane_4 < (k_151.count_8))
        {
            var m_46 : SwMotion_0 = sw_kept_0(lane_4, k_151.t_37);
            var dv_7 : vec3<f32>;
            var dw_4 : vec3<f32>;
            sw_summed_0(lane_4, &(dv_7), &(dw_4));
            sw_sum_none_0(lane_4);
            var force_14 : vec3<f32> = _S1843;
            var couple_2 : vec3<f32> = _S1843;
            if(tie_0 < u32(360))
            {
                i_90 = min(ties_0, u32(360) - tie_0);
            }
            else
            {
                i_90 = u32(0);
            }
            sw_add_pulls_0(tie_0, i_90, &(force_14), &(couple_2));
            var _S1949 : f32 = min(slack_4, deepest_0);
            if(inv_mass_19 > 0.0f)
            {
                var piece_3 : SwPiece_0 = sw_piece_of_0(at_81);
                var _S1950 : vec3<f32> = vec3<f32>(a_38.h_25);
                var _S1951 : vec3<f32> = m_46.v_29 + (dv_7 + ((force_14 + pushed_1) * vec3<f32>(piece_3.inv_mass_16) + _S1884) * _S1950);
                m_46.v_29 = _S1951;
                var _S1952 : vec3<f32> = couple_2 + (dw_4 / vec3<f32>(light_6.y) + turns_0);
                couple_2 = _S1952;
                var box_9 : Quat_0 = quat_mul_0(m_46.q_53, piece_3.box_4);
                var _S1953 : vec3<f32> = m_46.w_25 + rotate_0(box_9, piece_3.inv_inertia_2 * rotate_0(conj_0(box_9), _S1952)) * _S1950;
                m_46.w_25 = _S1953;
                m_46.u_21 = m_46.u_21 + _S1951 * _S1950;
                m_46.q_53 = normalized_0(quat_mul_0(sw_small_turn_0(_S1953 * _S1950), m_46.q_53));
                var _S1954 : f32 = length(_S1953);
                var _S1955 : f32 = m_46.far_0 + (_S1954 * a_38.h_25 * 1.00010001659393311f + 1.00000001168609742e-07f);
                m_46.far_0 = _S1955;
                m_46.t_26 = m_46.t_26 + a_38.h_25;
                sw_keep_0(lane_4, m_46, _S1955);
                var _S1956 : vec3<f32> = line_2.off_3 + (_S1951 - line_2.v_37) * _S1950;
                line_2.off_3 = _S1956;
                var _S1957 : f32 = line_2.far_1 + ((_S1954 - line_2.spin_1) * a_38.h_25 * 1.00010001659393311f + 1.00000001168609742e-07f);
                line_2.far_1 = _S1957;
                var gone_0 : u32 = (k_151.s_68 + u32(1)) % u32(8);
                var off_7 : f32 = length(_S1956) * 1.0010000467300415f;
                var strays_0 : bool = (any((vec2<f32>(off_7, _S1957) > (line_2.may_0))));
                if(strays_0)
                {
                    counts_0 = true;
                }
                else
                {
                    counts_0 = gone_0 == u32(0);
                }
                if(counts_0)
                {
                    var _S1958 : vec2<f32> = line_2.may_0;
                    var _S1959 : f32;
                    if(strays_0)
                    {
                        _S1959 = 4.0f;
                    }
                    else
                    {
                        _S1959 = 0.80000001192092896f;
                    }
                    line_2.may_0 = max(max(_S1958 * vec2<f32>(_S1959), vec2<f32>(4.0f) * vec2<f32>(off_7, line_2.far_1)), vec2<f32>(0.00019999999494758f, 0.00100000004749745f));
                    line_2.v_37 = m_46.v_29;
                    line_2.spin_1 = _S1954;
                    line_2.off_3 = _S1843;
                    line_2.far_1 = 0.0f;
                    if(strays_0)
                    {
                        var _S1960 : u32 = atomicOr(&(g_sw_strayed_0), u32(1));
                    }
                }
                var stray_6 : vec2<f32> = sw_line_stray_0(line_2, m_46, f32(u32(8) - gone_0) * a_38.h_25);
                g_sw_stray_0[lane_4] = stray_6;
                if(_S1887)
                {
                    sw_give_0(a_sw_out_at_0(k_151, k_151.first_14 + lane_4, ((k_151.s_68 + u32(1)) & (u32(1)))), sw_parity_0(k_151.s_68 + u32(1)), m_46, stray_6);
                }
                sw_pass_0(at_81 + u32(14), m_46, m_46.t_26 - a_38.h_25, a_38.pass_1);
            }
            slack_4 = _S1949;
        }
        hot_is_1 = back_2;
        loop
        {
            if(_S1887)
            {
                counts_0 = true;
            }
            else
            {
                counts_0 = _S1885;
            }
            if(counts_0)
            {
                _S1906 = hot_is_1 < strikers_4;
            }
            else
            {
                _S1906 = false;
            }
            if(_S1906)
            {
            }
            else
            {
                break;
            }
            sw_give_hits_0(a_sw_hits_at_0(k_151, id_128, ((k_151.s_68) & (u32(1))), hot_is_1), sw_parity_0(k_151.s_68), hot_is_1);
            hot_is_1 = hot_is_1 + u32(256);
        }
        device_group_barrier_0();
        k_151.s_68 = k_151.s_68 + u32(1);
        k_151.t_37 = k_151.t_37 + a_38.h_25;
        step_12 = held_5;
        ends_1 = ends_3;
        tile_1 = w_36;
        hist_4 = hist_5;
        slip_4 = slip_5;
        tos_0 = tos_1;
    }
    var done_0 : bool = (k_151.t_37 + a_38.h_25) > (a_38.end_15);
    if(lane_4 < (k_151.count_8))
    {
        if(inv_mass_19 != 0.0f)
        {
            sw_store_0(at_81 + u32(6), sw_kept_0(lane_4, k_151.t_37));
        }
        sw_0[at_81 + u32(14)][i32(3)] = slack_4;
        sw_0[at_81 + u32(10)] = vec4<f32>(line_2.v_37, line_2.spin_1);
        sw_0[at_81 + u32(11)] = vec4<f32>(line_2.off_3, line_2.far_1);
        sw_0[at_81 + u32(12)] = vec4<f32>(line_2.may_0, 0.0f, 0.0f);
    }
    if(_S1876)
    {
        sw_joint_keep_0(sw_side_0(ends_1.x), hist_4, slip_4);
    }
    m_42 = lane_4;
    loop
    {
        if(m_42 < strikers_4)
        {
        }
        else
        {
            break;
        }
        sw_store_0(sw_tile_mover_0(id_128, m_42), sw_striker_now_0(k_151.count_8 + m_42));
        w_36 = u32(0);
        loop
        {
            if(done_0)
            {
                still_1 = w_36 < u32(6);
            }
            else
            {
                still_1 = false;
            }
            if(still_1)
            {
            }
            else
            {
                break;
            }
            var _S1961 : u32 = atomicLoad(&(g_sw_acc_0[u32(6) * m_42 + w_36]));
            var _S1962 : u32 = atomicAdd(&(atom_0[a_sw_acc_0(m_42) + w_36]), _S1961);
            w_36 = w_36 + u32(1);
        }
        m_42 = m_42 + u32(256);
    }
    if(_S1855)
    {
        atomicStore(&(atom_0[words_6]), k_151.s_68);
        atomicStore(&(atom_0[_S1825]), (bitcast<u32>((k_151.t_37))));
        if((k_151.s_68) != begin_0)
        {
            sw_tell_strayed_0(k_151);
        }
    }
    device_group_barrier_0();
    if(done_0)
    {
        strikers_4 = u32(0);
    }
    else
    {
        strikers_4 = u32(1);
    }
    if((k_151.s_68) != begin_0)
    {
        tie_0 = u32(2);
    }
    else
    {
        tie_0 = u32(0);
    }
    return (strikers_4 | (tie_0));
}

fn sw_go_0( group_8 : u32,  groups_0 : u32,  lane_5 : u32)
{
    var of_0 : vec4<u32> = group_uniform4_0(vec4<u32>(sw_tiles_0(), sw_pieces_1(), sw_movers_0(), u32(0)), lane_5);
    var _S1963 : u32 = of_0.x;
    if(group_8 >= _S1963)
    {
        return;
    }
    var when_1 : vec4<u32> = group_uniform4_0((bitcast<vec4<u32>>((sw_0[i32(0)]))), lane_5);
    var a_39 : SwWhole_0;
    a_39.tiles_1 = _S1963;
    a_39.pieces_1 = of_0.y;
    a_39.strikers_3 = of_0.z;
    var _S1964 : f32 = (bitcast<f32>((when_1.x)));
    a_39.h_25 = _S1964;
    a_39.end_15 = (bitcast<f32>((when_1.z))) + 0.5f * _S1964;
    a_39.pass_1 = (bitcast<f32>((when_1.w)));
    var alone_0 : bool = (group_8 + groups_0) >= _S1963;
    var round_1 : u32;
    if(alone_0)
    {
        round_1 = params_0.sw_wait_0;
    }
    else
    {
        round_1 = u32(1);
    }
    a_39.patience_2 = round_1;
    var _S1965 : u32 = atomicLoad(&(atom_0[a_sw_tile_0(u32(0))]));
    var begin_1 : u32 = group_uniform_0(_S1965, lane_5);
    if((params_0.sw_film_0) != u32(0))
    {
        var _S1966 : u32 = begin_1 / params_0.sw_film_0;
        round_1 = (_S1966 + u32(1)) * params_0.sw_film_0;
    }
    else
    {
        round_1 = params_0.sw_steps_0;
    }
    a_39.limit_0 = round_1;
    round_1 = u32(0);
    loop
    {
        if(round_1 <= (params_0.sw_steps_0))
        {
        }
        else
        {
            break;
        }
        var t_46 : u32 = group_8;
        var all_3 : u32 = u32(0);
        loop
        {
            if(t_46 < (a_39.tiles_1))
            {
            }
            else
            {
                break;
            }
            var _S1967 : u32 = sw_tile_go_0(a_39, t_46, lane_5);
            var all_4 : u32 = (all_3 | (_S1967));
            t_46 = t_46 + groups_0;
            all_3 = all_4;
        }
        var _S1968 : bool;
        if(alone_0)
        {
            _S1968 = true;
        }
        else
        {
            _S1968 = all_3 != u32(3);
        }
        if(_S1968)
        {
            break;
        }
        round_1 = round_1 + u32(1);
    }
    return;
}

@compute
@workgroup_size(256, 1, 1)
fn fr_sw_run(@builtin(workgroup_id) group_9 : vec3<u32>, @builtin(local_invocation_index) lane_6 : u32)
{
    var _S1969 : u32 = atomicLoad(&(atom_0[a_sw_0(u32(13))]));
    var _S1970 : u32;
    if(_S1969 >= u32(4))
    {
        _S1970 = u32(1);
    }
    else
    {
        if((params_0.sw_film_0) != u32(0))
        {
            _S1970 = u32(0);
        }
        else
        {
            var _S1971 : u32 = sw_beside_1();
            _S1970 = _S1971;
        }
    }
    var groups_1 : u32 = group_uniform_0(_S1970, lane_6);
    var _S1972 : u32 = group_9.x;
    if(_S1972 < groups_1)
    {
        sw_go_0(_S1972, groups_1, lane_6);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_breaks(@builtin(global_invocation_id) id_129 : vec3<u32>)
{
    var j_60 : u32 = id_129.x;
    if(j_60 >= (sw_pieces_1()))
    {
        return;
    }
    var at_86 : u32 = sw_piece_0(j_60);
    if((sw_0[at_86].w) == 0.0f)
    {
        return;
    }
    if((sw_0[at_86 + u32(6)].w + sw_0[i32(0)].x) <= (sw_0[i32(0)].z + 0.5f * sw_0[i32(0)].x))
    {
        var _S1973 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(512));
    }
    var _S1974 : u32 = (bitcast<u32>((sw_0[at_86 + u32(5)].z)));
    var first_16 : u32 = (bitcast<u32>((sw_0[at_86 + u32(2)].w)));
    var _S1975 : u32 = sw_sides_1(at_86);
    var e_29 : u32 = first_16;
    loop
    {
        if(e_29 < (first_16 + _S1975))
        {
        }
        else
        {
            break;
        }
        var o_30 : u32 = sw_side_0(e_29);
        var tag_3 : u32 = (bitcast<u32>((sw_0[o_30].w)));
        var _S1976 : bool;
        if(((tag_3 & (u32(536870912)))) != u32(0))
        {
            _S1976 = true;
        }
        else
        {
            _S1976 = (sw_0[o_30 + u32(9)].x) < 1.0f;
        }
        if(_S1976)
        {
            e_29 = e_29 + u32(1);
            continue;
        }
        var _S1977 : bool;
        if(((tag_3 & (u32(2147483648)))) == u32(0))
        {
            _S1977 = (sw_0[sw_piece_0((tag_3 & (u32(268435455))))].w) > 0.0f;
        }
        else
        {
            _S1977 = false;
        }
        if(_S1977)
        {
            e_29 = e_29 + u32(1);
            continue;
        }
        var i_92 : u32 = (bitcast<u32>((sw_0[o_30 + u32(3)].w)));
        var _S1978 : u32 = w_alive_0() + i_92;
        if(work_0[_S1978] == u32(0))
        {
            e_29 = e_29 + u32(1);
            continue;
        }
        work_0[_S1978] = u32(0);
        var _S1979 : u32 = atomicOr(&(atom_0[a_dirty_0() + _S1974]), u32(1));
        var _S1980 : u32 = a_counters_0();
        var _S1981 : u32 = atomicAdd(&(atom_0[_S1980]), u32(1));
        var _S1982 : u32 = atomicAdd(&(atom_0[_S1980 + u32(1)]), u32(1));
        var _S1983 : u32 = atomicAdd(&(atom_0[_S1980 + u32(17)]), u32(1));
        event_broken_0(i_92);
        e_29 = e_29 + u32(1);
    }
    return;
}

fn sw_row_0( r_52 : u32,  row_11 : ptr<function, u32>,  ids_7 : ptr<function, vec4<u32>>) -> bool
{
    (*row_11) = cs_row_0(r_52);
    (*ids_7) = vec4<u32>(vec4<i32>(i32(0)));
    if(r_52 >= (cs_rows_0()))
    {
        return false;
    }
    var _S1984 : vec4<u32> = (bitcast<vec4<u32>>((engine_contacts_0[(*row_11)])));
    (*ids_7) = _S1984;
    var _S1985 : bool;
    if((_S1984.w) != u32(0))
    {
        _S1985 = (bitcast<u32>((colliders_0[u32(4) * (*ids_7).x].x))) < (params_0.max_bodies_0);
    }
    else
    {
        _S1985 = false;
    }
    if(_S1985)
    {
        _S1985 = (bitcast<u32>((colliders_0[u32(4) * (*ids_7).y].x))) < (params_0.max_bodies_0);
    }
    else
    {
        _S1985 = false;
    }
    return _S1985;
}

fn sw_row_gap_0( row_12 : u32,  ids_8 : vec4<u32>) -> vec3<f32>
{
    var a_40 : u32 = u32(7) * (bitcast<u32>((colliders_0[u32(4) * ids_8.x].x)));
    var b_123 : u32 = u32(7) * (bitcast<u32>((colliders_0[u32(4) * ids_8.y].x)));
    return bodies_0[b_123].xyz + rotate_0(quat_of_0(bodies_0[b_123 + u32(1)]), engine_contacts_0[row_12 + u32(3)].xyz) - (bodies_0[a_40].xyz + rotate_0(quat_of_0(bodies_0[a_40 + u32(1)]), engine_contacts_0[row_12 + u32(2)].xyz));
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_rows_a(@builtin(global_invocation_id) id_130 : vec3<u32>)
{
    var _S1986 : u32 = id_130.x;
    var row_13 : u32;
    var ids_9 : vec4<u32>;
    var _S1987 : bool = sw_row_0(_S1986, &(row_13), &(ids_9));
    if(_S1987)
    {
        lp_0[lp_anchor_0(_S1986, u32(0))] = vec4<f32>(sw_row_gap_0(row_13, ids_9), 0.0f);
    }
    return;
}

fn sw_within_0( c_55 : u32) -> bool
{
    var k_152 : u32 = collider_info_0[u32(2) * c_55].x;
    var _S1988 : bool;
    if(k_152 < (params_0.chunk_count_0))
    {
        _S1988 = work_0[w_carry_0() + k_152] != u32(0);
    }
    else
    {
        var _S1989 : u32 = atomicLoad(&(atom_0[a_sw_mover_0((bitcast<u32>((colliders_0[u32(4) * c_55].x))))]));
        _S1988 = _S1989 != u32(0);
    }
    return _S1988;
}

fn sw_striker_0( collider_0 : u32) -> bool
{
    return (collider_info_0[u32(2) * collider_0].x) >= (params_0.chunk_count_0);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_rows_b(@builtin(global_invocation_id) id_131 : vec3<u32>)
{
    var _S1990 : u32 = id_131.x;
    var row_14 : u32;
    var ids_10 : vec4<u32>;
    var _S1991 : bool = sw_row_0(_S1990, &(row_14), &(ids_10));
    if(!_S1991)
    {
        return;
    }
    var moved_1 : vec3<f32> = sw_row_gap_0(row_14, ids_10) - lp_0[lp_anchor_0(_S1990, u32(0))].xyz;
    var _S1992 : bool = sw_within_0(ids_10.x);
    var done_1 : bool;
    if(_S1992)
    {
        var _S1993 : bool = sw_within_0(ids_10.y);
        done_1 = _S1993;
    }
    else
    {
        done_1 = false;
    }
    if(done_1)
    {
        if(sw_striker_0(ids_10.x))
        {
            done_1 = sw_striker_0(ids_10.y);
        }
        else
        {
            done_1 = false;
        }
        done_1 = !done_1;
    }
    else
    {
        done_1 = false;
    }
    var _S1994 : bool;
    if((dot(moved_1, moved_1)) == 0.0f)
    {
        _S1994 = !done_1;
    }
    else
    {
        _S1994 = false;
    }
    if(_S1994)
    {
        return;
    }
    var _S1995 : f32 = dot(engine_contacts_0[row_14 + u32(1)].xyz, moved_1);
    var _S1996 : f32;
    if(done_1)
    {
        _S1996 = 1000.0f;
    }
    else
    {
        _S1996 = 0.0f;
    }
    var by_2 : f32 = _S1995 + _S1996;
    engine_contacts_0[row_14 + u32(1)][i32(3)] = engine_contacts_0[row_14 + u32(1)][i32(3)] + by_2;
    engine_contacts_0[row_14 + u32(2)][i32(3)] = engine_contacts_0[row_14 + u32(2)][i32(3)] + by_2;
    engine_contacts_0[row_14 + u32(4)][i32(3)] = 0.0f;
    engine_contacts_0[row_14 + u32(5)][i32(3)] = 0.0f;
    engine_contacts_0[row_14 + u32(6)] = vec4<f32>(1.0f, 1.0f, 0.0f, engine_contacts_0[row_14 + u32(6)].w + dot(engine_contacts_0[row_14 + u32(4)].xyz, moved_1));
    engine_contacts_0[row_14 + u32(7)][i32(0)] = engine_contacts_0[row_14 + u32(7)][i32(0)] + dot(engine_contacts_0[row_14 + u32(5)].xyz, moved_1);
    engine_contacts_0[row_14 + u32(7)][i32(1)] = 0.0f;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_rep(@builtin(global_invocation_id) id_132 : vec3<u32>)
{
    var j_61 : u32 = id_132.x;
    if(j_61 < (sw_pieces_1()))
    {
        var _S1997 : u32 = atomicMax(&(atom_0[a_sw_rep_0(body_of_0((bitcast<u32>((sw_0[sw_piece_0(j_61) + u32(5)].w)))))]), ~j_61);
    }
    return;
}

fn sw_angle_0( q_64 : Quat_0) -> vec3<f32>
{
    var u_28 : vec3<f32> = vec3<f32>(q_64.x_0, q_64.y_0, q_64.z_0);
    var s_79 : f32 = length(u_28);
    var u_29 : vec3<f32>;
    var w_37 : f32;
    if((q_64.w_0) < 0.0f)
    {
        var _S1998 : f32 = - q_64.w_0;
        u_29 = (vec3<f32>(0) - u_28);
        w_37 = _S1998;
    }
    else
    {
        u_29 = u_28;
        w_37 = q_64.w_0;
    }
    if(s_79 < 9.99999997475242708e-07f)
    {
        u_29 = vec3<f32>(2.0f) * u_29;
    }
    else
    {
        u_29 = u_29 * vec3<f32>((2.0f * atan2(s_79, w_37) / s_79));
    }
    return u_29;
}

fn sw_first_0( slot_36 : u32) -> u32
{
    var _S1999 : u32 = atomicLoad(&(atom_0[a_sw_rep_0(slot_36)]));
    return ~_S1999;
}

fn sw_add3_0( at_87 : u32,  x_52 : vec3<f32>,  scale_17 : f32)
{
    add64w_0(at_87, x_52.x, scale_17);
    add64w_0(at_87 + u32(2), x_52.y, scale_17);
    add64w_0(at_87 + u32(4), x_52.z, scale_17);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_sum(@builtin(global_invocation_id) id_133 : vec3<u32>)
{
    var j_62 : u32 = id_133.x;
    if(j_62 >= (sw_pieces_1()))
    {
        return;
    }
    var at_88 : u32 = sw_piece_0(j_62);
    var slot_37 : u32 = body_of_0((bitcast<u32>((sw_0[at_88 + u32(5)].w))));
    var b_124 : u32 = u32(7) * slot_37;
    var _S2000 : bool;
    if((bodies_0[b_124].w) == 0.0f)
    {
        _S2000 = true;
    }
    else
    {
        _S2000 = (sw_0[at_88].w) == 0.0f;
    }
    if(_S2000)
    {
        return;
    }
    var m_47 : SwMotion_0 = sw_motion_0(at_88 + u32(6));
    var mass_3 : f32 = 1.0f / sw_0[at_88].w;
    var d_47 : vec3<f32> = sw_0[at_88].xyz - from_rubble_0(bodies_0[b_124].xyz);
    var _S2001 : u32 = at_88 + u32(3);
    var box_10 : Quat_0 = quat_mul_0(m_47.q_53, quat_of_0(sw_0[_S2001]));
    var rest_4 : Quat_0 = quat_of_0(sw_0[_S2001]);
    var inertia_4 : vec3<f32> = vec3<f32>(1.0f) / sw_0[at_88 + u32(2)].xyz;
    var spin_4 : vec3<f32> = rotate_0(box_10, inertia_4 * rotate_0(conj_0(box_10), m_47.w_25));
    var turned_0 : vec3<f32> = rotate_0(rest_4, inertia_4 * rotate_0(conj_0(rest_4), sw_angle_0(quat_of_0(sw_0[at_88 + u32(15)]))));
    var place_17 : vec3<f32> = sw_0[at_88 + u32(14)].xyz;
    var _S2002 : u32 = sw_first_0(slot_37);
    var a_41 : u32 = a_sw_sum_0(_S2002);
    add64w_0(a_41, mass_3, params_0.scale_m_0);
    var _S2003 : vec3<f32> = vec3<f32>(mass_3);
    sw_add3_0(a_41 + u32(2), _S2003 * place_17, params_0.scale_m_0 * 6.5536e+04f);
    sw_add3_0(a_41 + u32(8), _S2003 * m_47.v_29, params_0.scale_m_0 * 4096.0f);
    sw_add3_0(a_41 + u32(14), _S2003 * cross(d_47 + m_47.u_21, m_47.v_29) + spin_4, params_0.scale_s_0 * 1024.0f);
    sw_add3_0(a_41 + u32(20), _S2003 * cross(d_47, place_17) + turned_0, params_0.scale_s_0 * 6.5536e+04f);
    sw_add3_0(a_41 + u32(26), _S2003 * m_47.u_21, params_0.scale_m_0 * 6.5536e+04f);
    return;
}

fn sw_mark_0( slot_38 : u32)
{
    var at_89 : u32 = u32(7) * slot_38 + u32(2);
    bodies_0[at_89][i32(3)] = (bitcast<f32>((((bitcast<u32>((bodies_0[at_89].w))) | (u32(65536))))));
    return;
}

fn sw_read3_0( at_90 : u32,  scale_18 : f32) -> vec3<f32>
{
    var _S2004 : f32 = read64_0(at_90, scale_18);
    var _S2005 : f32 = read64_0(at_90 + u32(2), scale_18);
    var _S2006 : f32 = read64_0(at_90 + u32(4), scale_18);
    return vec3<f32>(_S2004, _S2005, _S2006);
}

fn sw_body_spin_0( b_125 : u32,  turn_1 : Quat_0,  x_53 : vec3<f32>) -> vec3<f32>
{
    var q_65 : Quat_0 = quat_mul_0(turn_1, quat_of_0(bodies_0[b_125 + u32(1)]));
    return rotate_0(q_65, bodies_0[b_125 + u32(2)].xyz * rotate_0(conj_0(q_65), x_53));
}

fn sw_turn_to_rubble_0( q_66 : Quat_0) -> Quat_0
{
    return quat_of_0(vec4<f32>(to_rubble_0(vec3<f32>(q_66.x_0, q_66.y_0, q_66.z_0)), q_66.w_0));
}

fn sw_leave_0( slot_39 : u32,  u_30 : vec3<f32>,  angle_0 : vec3<f32>,  v_45 : vec3<f32>,  w_38 : vec3<f32>,  v_engine_0 : vec3<f32>)
{
    var _S2007 : f32 = min(sw_0[i32(0)].z, params_0.dt_0);
    sw_mark_0(slot_39);
    var a_42 : f32 = length(angle_0);
    var _S2008 : vec3<f32>;
    if(a_42 > 9.99999971718068537e-10f)
    {
        _S2008 = angle_0 * vec3<f32>((sin(0.5f * a_42) / a_42));
    }
    else
    {
        _S2008 = vec3<f32>(0.5f) * angle_0;
    }
    var _S2009 : vec3<f32> = vec3<f32>(_S2007);
    var b_126 : u32 = u32(7) * slot_39;
    var _S2010 : vec3<f32> = bodies_0[b_126].xyz + to_rubble_0(u_30 - v_45 * _S2009);
    var _S2011 : Quat_0 = normalized_0(quat_mul_0(sw_turn_to_rubble_0(quat_mul_0(sw_small_turn_0((vec3<f32>(0) - w_38) * _S2009), quat_of_0(vec4<f32>(_S2008, cos(0.5f * a_42))))), quat_of_0(bodies_0[b_126 + u32(1)])));
    var region_12 : u32 = u32(0);
    loop
    {
        if(region_12 < u32(2))
        {
        }
        else
        {
            break;
        }
        var to_10 : u32 = u32(7) * (slot_39 + region_12 * params_0.max_bodies_0);
        bodies_0[to_10] = vec4<f32>(_S2010, bodies_0[to_10].w);
        bodies_0[to_10 + u32(1)] = quat_vec_0(_S2011);
        var _S2012 : u32 = to_10 + u32(3);
        bodies_0[_S2012] = vec4<f32>(to_rubble_0(v_engine_0), bodies_0[_S2012].w);
        var _S2013 : u32 = to_10 + u32(4);
        bodies_0[_S2013] = vec4<f32>(to_rubble_0(w_38), bodies_0[_S2013].w);
        region_12 = region_12 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_apply(@builtin(global_invocation_id) id_134 : vec3<u32>)
{
    var j_63 : u32 = id_134.x;
    if(j_63 >= (sw_pieces_1()))
    {
        return;
    }
    var _S2014 : u32 = sw_piece_0(j_63) + u32(5);
    var slot_40 : u32 = body_of_0((bitcast<u32>((sw_0[_S2014].w))));
    var b_127 : u32 = u32(7) * slot_40;
    var _S2015 : u32 = sw_first_0(slot_40);
    if(_S2015 != j_63)
    {
        return;
    }
    if((bodies_0[b_127].w) == 0.0f)
    {
        var i_93 : u32 = atomicAdd(&(atom_0[a_sw_0(u32(5))]), u32(1));
        if(i_93 >= u32(4096))
        {
            var _S2016 : u32 = atomicOr(&(atom_0[a_counters_0() + u32(3)]), u32(512));
        }
        else
        {
            sw_mark_0(slot_40);
            atomicStore(&(atom_0[a_sw_still_0(i_93)]), slot_40 + u32(1));
        }
        return;
    }
    var a_43 : u32 = a_sw_sum_0(j_63);
    var mass_4 : f32 = read64_0(a_43, params_0.scale_m_0);
    if(!(mass_4 > 0.0f))
    {
        return;
    }
    var _S2017 : vec3<f32> = sw_read3_0(a_43 + u32(2), params_0.scale_m_0 * 6.5536e+04f);
    var _S2018 : vec3<f32> = vec3<f32>(mass_4);
    var u_31 : vec3<f32> = _S2017 / _S2018;
    var _S2019 : vec3<f32> = sw_read3_0(a_43 + u32(8), params_0.scale_m_0 * 4096.0f);
    var v_46 : vec3<f32> = _S2019 / _S2018;
    var _S2020 : f32 = min(1.0f / (mass_4 * bodies_0[b_127].w), 1.0f);
    var _S2021 : vec3<f32> = sw_read3_0(a_43 + u32(14), params_0.scale_s_0 * 1024.0f);
    var _S2022 : vec3<f32> = sw_read3_0(a_43 + u32(26), params_0.scale_m_0 * 6.5536e+04f);
    var _S2023 : vec3<f32> = vec3<f32>(_S2020);
    var l_21 : vec3<f32> = (_S2021 - cross(_S2022, v_46)) * _S2023;
    var _S2024 : vec3<f32> = sw_read3_0(a_43 + u32(20), params_0.scale_s_0 * 6.5536e+04f);
    var angle_1 : vec3<f32> = from_rubble_0(sw_body_spin_0(b_127, quat_of_0(vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f)), to_rubble_0(_S2024 * _S2023)));
    sw_leave_0(slot_40, u_31, angle_1, v_46, from_rubble_0(sw_body_spin_0(b_127, sw_turn_to_rubble_0(sw_small_turn_0(angle_1)), to_rubble_0(l_21))), v_46 - vec3<f32>(sw_0[_S2014].x) * vec3<f32>(params_0.gx_0, params_0.gy_0, params_0.gz_0) * vec3<f32>(sw_0[i32(0)].z));
    return;
}

fn sw_carry_0( mover_5 : u32,  h_26 : f32) -> SwMotion_0
{
    var a_44 : u32 = a_sw_acc_0(mover_5);
    var _S2025 : u32 = atomicLoad(&(atom_0[a_44]));
    var _S2026 : f32 = f32((bitcast<i32>((_S2025))));
    var _S2027 : u32 = atomicLoad(&(atom_0[a_44 + u32(1)]));
    var _S2028 : f32 = f32((bitcast<i32>((_S2027))));
    var _S2029 : u32 = atomicLoad(&(atom_0[a_44 + u32(2)]));
    var dv_8 : vec3<f32> = vec3<f32>(_S2026, _S2028, f32((bitcast<i32>((_S2029))))) / vec3<f32>(4.194304e+06f);
    var _S2030 : u32 = atomicLoad(&(atom_0[a_44 + u32(3)]));
    var _S2031 : f32 = f32((bitcast<i32>((_S2030))));
    var _S2032 : u32 = atomicLoad(&(atom_0[a_44 + u32(4)]));
    var _S2033 : f32 = f32((bitcast<i32>((_S2032))));
    var _S2034 : u32 = atomicLoad(&(atom_0[a_44 + u32(5)]));
    return sw_carried_0(sw_motion_0(sw_mover_0(mover_5) + u32(8)), dv_8, vec3<f32>(_S2031, _S2033, f32((bitcast<i32>((_S2034))))) / vec3<f32>(1.048576e+06f), h_26);
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_leave(@builtin(global_invocation_id) id_135 : vec3<u32>)
{
    var mover_6 : u32 = id_135.x;
    var _S2035 : bool;
    if(mover_6 >= (sw_movers_0()))
    {
        _S2035 = true;
    }
    else
    {
        _S2035 = (sw_pieces_1()) == u32(0);
    }
    if(_S2035)
    {
        return;
    }
    var m_48 : SwMotion_0 = sw_carry_0(mover_6, sw_0[i32(0)].x);
    var at_91 : u32 = sw_mover_0(mover_6);
    var _S2036 : u32 = at_91 + u32(12);
    sw_pass_0(_S2036, m_48, m_48.t_26 - sw_0[i32(0)].x, sw_0[i32(0)].w);
    sw_store_0(at_91 + u32(4), m_48);
    sw_leave_0((bitcast<u32>((sw_0[at_91 + u32(1)].w))), sw_0[_S2036].xyz, sw_angle_0(quat_of_0(sw_0[at_91 + u32(13)])), m_48.v_29, m_48.w_25, m_48.v_29);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn fr_sw_clean(@builtin(global_invocation_id) id_136 : vec3<u32>)
{
    var j_64 : u32 = id_136.x;
    var _S2037 : u32 = a_counters_0();
    var _S2038 : u32 = atomicLoad(&(atom_0[_S2037 + u32(18)]));
    if(j_64 < _S2038)
    {
        atomicStore(&(atom_0[a_sw_slot_0(work_0[w_cs_bodies_0() + j_64])]), u32(0));
    }
    var _S2039 : u32 = atomicLoad(&(atom_0[_S2037 + u32(19)]));
    if(j_64 >= _S2039)
    {
        return;
    }
    var k_153 : u32 = work_0[w_cs_list_0() + j_64];
    atomicStore(&(atom_0[a_sw_rep_0(body_of_0(work_0[w_cs_list_0() + j_64]))]), u32(0));
    work_0[w_carry_0() + k_153] = u32(0);
    if(j_64 >= (params_0.sw_pieces_0))
    {
        return;
    }
    var w_39 : u32 = u32(0);
    loop
    {
        if(w_39 < u32(36))
        {
        }
        else
        {
            break;
        }
        atomicStore(&(atom_0[a_sw_sum_0(j_64) + w_39]), u32(0));
        w_39 = w_39 + u32(1);
    }
    return;
}

