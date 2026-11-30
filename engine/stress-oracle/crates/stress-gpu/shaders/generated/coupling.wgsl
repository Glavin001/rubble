@binding(5) @group(0) var<storage, read> counters_0 : array<u32>;

struct IngestParams_std140_0
{
    @align(16) row_offset_0 : u32,
    @align(4) max_rows_0 : u32,
    @align(8) substep_0 : u32,
    @align(4) chunk_count_0 : u32,
    @align(16) record_count_0 : u32,
    @align(4) max_bodies_0 : u32,
    @align(8) h_0 : f32,
    @align(4) gate_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : IngestParams_std140_0;
@binding(11) @group(0) var<storage, read_write> row_counts_0 : array<u32>;

@binding(14) @group(0) var<storage, read> awake_list_0 : array<u32>;

struct EngineBody_std430_0
{
    @align(16) pos_inv_mass_0 : vec4<f32>,
    @align(16) rot_0 : vec4<f32>,
    @align(16) inv_inertia_flags_0 : vec4<f32>,
    @align(16) vel_sleep_0 : vec4<f32>,
    @align(16) ang_vel_gen_0 : vec4<f32>,
    @align(16) initial_pos_0 : vec4<f32>,
    @align(16) initial_rot_0 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read_write> start_bodies_0 : array<EngineBody_std430_0>;

@binding(3) @group(0) var<storage, read> bodies_0 : array<EngineBody_std430_0>;

struct Record_std430_0
{
    @align(16) ids_0 : vec4<u32>,
    @align(16) point_0 : vec4<f32>,
    @align(16) impulse_0 : vec4<f32>,
    @align(16) other_0 : vec4<f32>,
    @align(16) key_0 : vec4<u32>,
};

@binding(7) @group(0) var<storage, read_write> records_0 : array<Record_std430_0>;

struct EngineContactRow_std430_0
{
    @align(16) ids_1 : vec4<u32>,
    @align(16) normal_pen_0 : vec4<f32>,
    @align(16) anchor_a_0 : vec4<f32>,
    @align(16) anchor_b_0 : vec4<f32>,
    @align(16) t1_lambda_n_0 : vec4<f32>,
    @align(16) t2_lambda_t1_0 : vec4<f32>,
    @align(16) kn_kt_lt2_c0t1_0 : vec4<f32>,
    @align(16) tail_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> contacts_0 : array<EngineContactRow_std430_0>;

struct EngineCollider_std430_0
{
    @align(16) ids_2 : vec4<u32>,
    @align(16) local_pos_0 : vec4<f32>,
    @align(16) local_rot_0 : vec4<f32>,
    @align(16) params_1 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> colliders_0 : array<EngineCollider_std430_0>;

struct ColliderInfo_std430_0
{
    @align(16) a_0 : vec4<u32>,
    @align(16) b_0 : vec4<f32>,
};

@binding(6) @group(0) var<storage, read> collider_info_0 : array<ColliderInfo_std430_0>;

@binding(10) @group(0) var<storage, read_write> counts_0 : array<atomic<u32>>;

@binding(8) @group(0) var<storage, read_write> sort_0 : array<u32>;

@binding(12) @group(0) var<storage, read_write> scan_blocks_0 : array<u32>;

@binding(9) @group(0) var<storage, read_write> manifolds_0 : array<Record_std430_0>;

@binding(13) @group(0) var<storage, read_write> gate_1 : array<u32>;

fn isinf_0( x_0 : f32) -> bool
{
    var _S1 : u32 = (bitcast<u32>((x_0)));
    var _S2 : u32 = (_S1 & (u32(8388607)));
    var _S3 : bool;
    if(((((_S1 >> (u32(23)))) & (u32(255)))) == u32(255))
    {
        _S3 = _S2 == u32(0);
    }
    else
    {
        _S3 = false;
    }
    return _S3;
}

fn isnan_0( x_1 : f32) -> bool
{
    var _S4 : u32 = (bitcast<u32>((x_1)));
    var _S5 : u32 = (_S4 & (u32(8388607)));
    var _S6 : bool;
    if(((((_S4 >> (u32(23)))) & (u32(255)))) == u32(255))
    {
        _S6 = _S5 != u32(0);
    }
    else
    {
        _S6 = false;
    }
    return _S6;
}

fn isinf_1( x_2 : vec3<f32>) -> vec3<bool>
{
    var result_0 : vec3<bool>;
    var i_0 : i32 = i32(0);
    loop
    {
        if(i_0 < i32(3))
        {
        }
        else
        {
            break;
        }
        result_0[i_0] = isinf_0(x_2[i_0]);
        i_0 = i_0 + i32(1);
    }
    return result_0;
}

fn isnan_1( x_3 : vec3<f32>) -> vec3<bool>
{
    var result_1 : vec3<bool>;
    var i_1 : i32 = i32(0);
    loop
    {
        if(i_1 < i32(3))
        {
        }
        else
        {
            break;
        }
        result_1[i_1] = isnan_0(x_3[i_1]);
        i_1 = i_1 + i32(1);
    }
    return result_1;
}

@compute
@workgroup_size(1, 1, 1)
fn ingest_prep_rows(@builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S7 : u32 = min(counters_0[i32(2)], params_0.max_rows_0);
    row_counts_0[params_0.substep_0] = counters_0[i32(2)];
    row_counts_0[i32(512)] = (_S7 + u32(63)) / u32(64);
    row_counts_0[i32(513)] = u32(1);
    row_counts_0[i32(514)] = u32(1);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn ingest_prep_merge(@builtin(global_invocation_id) id_1 : vec3<u32>)
{
    var stride_0 : u32 = u32(2) * params_0.max_rows_0;
    var _S8 : u32;
    if(stride_0 > u32(0))
    {
        var _S9 : u32 = (params_0.record_count_0 + stride_0 - u32(1)) / stride_0;
        _S8 = _S9;
    }
    else
    {
        _S8 = u32(0);
    }
    var live_records_0 : u32 = u32(0);
    var s_0 : u32 = u32(0);
    loop
    {
        if(s_0 < _S8)
        {
        }
        else
        {
            break;
        }
        var _S10 : u32 = min(row_counts_0[s_0], params_0.max_rows_0);
        if(_S10 > u32(0))
        {
            var end_rec_0 : u32 = s_0 * stride_0 + u32(2) * _S10;
            var live_records_1 : u32;
            if(end_rec_0 > live_records_0)
            {
                live_records_1 = end_rec_0;
            }
            else
            {
                live_records_1 = live_records_0;
            }
            live_records_0 = live_records_1;
        }
        s_0 = s_0 + u32(1);
    }
    var _S11 : u32 = min(live_records_0, params_0.record_count_0);
    row_counts_0[i32(515)] = _S11;
    row_counts_0[i32(516)] = (_S11 + u32(63)) / u32(64);
    row_counts_0[i32(517)] = u32(1);
    row_counts_0[i32(518)] = u32(1);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn ingest_prep_awake(@builtin(global_invocation_id) id_2 : vec3<u32>)
{
    row_counts_0[i32(520)] = (min(counters_0[i32(0)], params_0.max_bodies_0) + u32(63)) / u32(64);
    row_counts_0[i32(521)] = u32(1);
    row_counts_0[i32(522)] = u32(1);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn ingest_copy_awake(@builtin(global_invocation_id) id_3 : vec3<u32>)
{
    var _S12 : u32 = id_3.x;
    if(_S12 >= (min(counters_0[i32(0)], params_0.max_bodies_0)))
    {
        return;
    }
    var b_1 : u32 = awake_list_0[_S12];
    if(b_1 < (params_0.max_bodies_0))
    {
        start_bodies_0[b_1] = bodies_0[b_1];
    }
    return;
}

fn rotate_q_0( q_0 : vec4<f32>,  v_0 : vec3<f32>) -> vec3<f32>
{
    var u_0 : vec3<f32> = q_0.xyz;
    var t_0 : vec3<f32> = vec3<f32>(2.0f) * cross(u_0, v_0);
    return v_0 + vec3<f32>(q_0.w) * t_0 + cross(u_0, t_0);
}

struct ColliderInfo_0
{
     a_0 : vec4<u32>,
     b_0 : vec4<f32>,
};

fn point_velocity_0( info_0 : ColliderInfo_0,  body_0 : u32,  p_0 : vec3<f32>) -> vec3<f32>
{
    if((info_0.a_0.z) != u32(2))
    {
        return vec3<f32>(0.0f);
    }
    return start_bodies_0[body_0].vel_sleep_0.xyz + cross(start_bodies_0[body_0].ang_vel_gen_0.xyz, p_0 - start_bodies_0[body_0].pos_inv_mass_0.xyz);
}

fn to_zup_0( v_1 : vec3<f32>) -> vec3<f32>
{
    return vec3<f32>(v_1.x, - v_1.z, v_1.y);
}

struct Record_0
{
     ids_0 : vec4<u32>,
     point_0 : vec4<f32>,
     impulse_0 : vec4<f32>,
     other_0 : vec4<f32>,
     key_0 : vec4<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn ingest_rows(@builtin(global_invocation_id) id_4 : vec3<u32>)
{
    var i_2 : u32 = id_4.x;
    if(i_2 >= (params_0.max_rows_0))
    {
        return;
    }
    var base_0 : u32 = u32(2) * (params_0.substep_0 * params_0.max_rows_0 + i_2);
    if(i_2 == u32(0))
    {
        row_counts_0[params_0.substep_0] = counters_0[i32(2)];
    }
    if(i_2 >= counters_0[i32(2)])
    {
        return;
    }
    var none_0 : Record_0;
    none_0.ids_0 = vec4<u32>(u32(4294967295), u32(4294967295), base_0, u32(0));
    var _S13 : vec4<f32> = vec4<f32>(0.0f);
    none_0.point_0 = _S13;
    none_0.impulse_0 = _S13;
    none_0.other_0 = _S13;
    none_0.key_0 = vec4<u32>(vec4<i32>(i32(0)));
    records_0[base_0].ids_0 = none_0.ids_0;
    records_0[base_0].point_0 = none_0.point_0;
    records_0[base_0].impulse_0 = none_0.impulse_0;
    records_0[base_0].other_0 = none_0.other_0;
    records_0[base_0].key_0 = none_0.key_0;
    var _S14 : u32 = base_0 + u32(1);
    none_0.ids_0[i32(2)] = _S14;
    records_0[_S14].ids_0 = none_0.ids_0;
    records_0[_S14].point_0 = none_0.point_0;
    records_0[_S14].impulse_0 = none_0.impulse_0;
    records_0[_S14].other_0 = none_0.other_0;
    records_0[_S14].key_0 = none_0.key_0;
    var c_0 : EngineContactRow_std430_0 = contacts_0[params_0.row_offset_0 + i_2];
    if((c_0.ids_1.w) == u32(0))
    {
        return;
    }
    var n_0 : vec3<f32> = c_0.normal_pen_0.xyz;
    var jb_0 : vec3<f32> = (vec3<f32>(0) - (n_0 * vec3<f32>(c_0.t1_lambda_n_0.w) + c_0.t1_lambda_n_0.xyz * vec3<f32>(c_0.t2_lambda_t1_0.w) + c_0.t2_lambda_t1_0.xyz * vec3<f32>(c_0.kn_kt_lt2_c0t1_0.z))) * vec3<f32>(params_0.h_0);
    var _S15 : bool;
    if((all((jb_0 == vec3<f32>(0.0f)))))
    {
        _S15 = true;
    }
    else
    {
        _S15 = (any((isnan_1(jb_0))));
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        _S15 = (any((isinf_1(jb_0))));
    }
    if(_S15)
    {
        return;
    }
    var _S16 : u32 = c_0.ids_1.x;
    var _S17 : u32 = c_0.ids_1.y;
    var _S18 : u32 = colliders_0[_S16].ids_2.x;
    var ba_0 : EngineBody_std430_0 = bodies_0[_S18];
    var _S19 : u32 = colliders_0[_S17].ids_2.x;
    var bb_0 : EngineBody_std430_0 = bodies_0[_S19];
    var _S20 : vec3<f32> = (ba_0.pos_inv_mass_0.xyz + rotate_q_0(ba_0.rot_0, c_0.anchor_a_0.xyz) + (bb_0.pos_inv_mass_0.xyz + rotate_q_0(bb_0.rot_0, c_0.anchor_b_0.xyz))) * vec3<f32>(0.5f);
    var _S21 : ColliderInfo_std430_0 = collider_info_0[_S16];
    var _S22 : ColliderInfo_std430_0 = collider_info_0[_S17];
    var side_0 : u32 = u32(0);
    loop
    {
        if(side_0 < u32(2))
        {
        }
        else
        {
            break;
        }
        var _S23 : bool = side_0 == u32(0);
        var mine_0 : ColliderInfo_0;
        if(_S23)
        {
            mine_0.a_0 = _S21.a_0;
            mine_0.b_0 = _S21.b_0;
        }
        else
        {
            mine_0.a_0 = _S22.a_0;
            mine_0.b_0 = _S22.b_0;
        }
        var other_1 : ColliderInfo_0;
        if(_S23)
        {
            other_1.a_0 = _S22.a_0;
            other_1.b_0 = _S22.b_0;
        }
        else
        {
            other_1.a_0 = _S21.a_0;
            other_1.b_0 = _S21.b_0;
        }
        var mine_body_0 : u32;
        if(_S23)
        {
            mine_body_0 = _S18;
        }
        else
        {
            mine_body_0 = _S19;
        }
        var other_body_0 : u32;
        if(_S23)
        {
            other_body_0 = _S19;
        }
        else
        {
            other_body_0 = _S18;
        }
        var _S24 : ColliderInfo_0 = mine_0;
        var _S25 : u32 = mine_0.a_0.x;
        if(_S25 == u32(4294967295))
        {
            _S15 = true;
        }
        else
        {
            _S15 = (_S24.a_0.w) == u32(0);
        }
        var _S26 : bool;
        if(_S15)
        {
            _S26 = true;
        }
        else
        {
            _S26 = (other_1.a_0.z) == u32(0);
        }
        if(_S26)
        {
            side_0 = side_0 + u32(1);
            continue;
        }
        var j_0 : vec3<f32>;
        if(_S23)
        {
            j_0 = (vec3<f32>(0) - jb_0);
        }
        else
        {
            j_0 = jb_0;
        }
        var push_0 : vec3<f32>;
        if(_S23)
        {
            push_0 = (vec3<f32>(0) - n_0);
        }
        else
        {
            push_0 = n_0;
        }
        var _S27 : f32 = max(dot(point_velocity_0(other_1, other_body_0, _S20) - point_velocity_0(mine_0, mine_body_0, _S20), push_0), 0.0f);
        var r_0 : Record_0;
        var _S28 : ColliderInfo_0 = other_1;
        var _S29 : u32;
        if((other_1.a_0.z) == u32(2))
        {
            _S29 = _S28.a_0.y;
        }
        else
        {
            _S29 = u32(4294967295);
        }
        var _S30 : u32 = base_0 + side_0;
        r_0.ids_0 = vec4<u32>(_S25, _S29, _S30, u32(1));
        var jz_0 : vec3<f32> = to_zup_0(j_0);
        r_0.point_0 = vec4<f32>(to_zup_0(_S20), length(jz_0));
        r_0.impulse_0 = vec4<f32>(jz_0, _S27);
        r_0.other_0 = other_1.b_0;
        var _S31 : u32 = params_0.substep_0;
        var _S32 : u32;
        if(_S23)
        {
            _S32 = _S16;
        }
        else
        {
            _S32 = _S17;
        }
        var _S33 : u32;
        if(_S23)
        {
            _S33 = _S17;
        }
        else
        {
            _S33 = _S16;
        }
        r_0.key_0 = vec4<u32>(_S31, _S32, _S33, u32(2) * c_0.ids_1.z + side_0);
        records_0[_S30].ids_0 = r_0.ids_0;
        records_0[_S30].point_0 = r_0.point_0;
        records_0[_S30].impulse_0 = r_0.impulse_0;
        records_0[_S30].other_0 = r_0.other_0;
        records_0[_S30].key_0 = r_0.key_0;
        side_0 = side_0 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn ingest_clear(@builtin(global_invocation_id) id_5 : vec3<u32>)
{
    var _S34 : u32 = id_5.x;
    if(_S34 < (u32(2) * params_0.chunk_count_0))
    {
        atomicStore(&(counts_0[_S34]), u32(0));
    }
    return;
}

fn record_live_0( slot_0 : u32) -> bool
{
    var per_0 : u32 = u32(2) * params_0.max_rows_0;
    var _S35 : u32 = slot_0 % per_0;
    var _S36 : u32 = _S35 / u32(2);
    var _S37 : u32 = slot_0 / per_0;
    return _S36 < row_counts_0[_S37];
}

@compute
@workgroup_size(64, 1, 1)
fn ingest_count(@builtin(global_invocation_id) id_6 : vec3<u32>)
{
    var _S38 : u32 = id_6.x;
    var _S39 : bool;
    if(_S38 >= (params_0.record_count_0))
    {
        _S39 = true;
    }
    else
    {
        var _S40 : bool = record_live_0(_S38);
        _S39 = !_S40;
    }
    if(_S39)
    {
        return;
    }
    var r_1 : Record_std430_0 = records_0[_S38];
    if((records_0[_S38].ids_0.w) != u32(0))
    {
        var _S41 : u32 = atomicAdd(&(counts_0[r_1.ids_0.x]), u32(1));
    }
    return;
}

var<workgroup> g_scan_0 : array<u32, i32(1024)>;

fn group_scan_0( tid_0 : u32)
{
    workgroupBarrier();
    var step_0 : u32 = u32(1);
    loop
    {
        if(step_0 < u32(1024))
        {
        }
        else
        {
            break;
        }
        var add_0 : u32;
        if(tid_0 >= step_0)
        {
            add_0 = g_scan_0[tid_0 - step_0];
        }
        else
        {
            add_0 = u32(0);
        }
        workgroupBarrier();
        g_scan_0[tid_0] = g_scan_0[tid_0] + add_0;
        workgroupBarrier();
        step_0 = (step_0 << (u32(1)));
    }
    return;
}

@compute
@workgroup_size(1024, 1, 1)
fn ingest_scan(@builtin(local_invocation_id) thread_0 : vec3<u32>, @builtin(workgroup_id) group_0 : vec3<u32>)
{
    var tid_1 : u32 = thread_0.x;
    var _S42 : u32 = group_0.x;
    var k_0 : u32 = _S42 * u32(1024) + tid_1;
    var _S43 : bool = k_0 < (params_0.chunk_count_0);
    var v_2 : u32;
    if(_S43)
    {
        var _S44 : u32 = atomicLoad(&(counts_0[k_0]));
        v_2 = _S44;
    }
    else
    {
        v_2 = u32(0);
    }
    g_scan_0[tid_1] = v_2;
    group_scan_0(tid_1);
    if(_S43)
    {
        sort_0[k_0] = g_scan_0[tid_1] - v_2;
    }
    if(tid_1 == u32(1023))
    {
        scan_blocks_0[_S42] = g_scan_0[i32(1023)];
    }
    return;
}

@compute
@workgroup_size(1024, 1, 1)
fn ingest_scan_blocks(@builtin(local_invocation_id) thread_1 : vec3<u32>)
{
    var tid_2 : u32 = thread_1.x;
    var _S45 : u32 = (params_0.chunk_count_0 + u32(1023)) / u32(1024);
    var base_1 : u32 = u32(0);
    var carry_0 : u32 = u32(0);
    loop
    {
        if(base_1 < _S45)
        {
        }
        else
        {
            break;
        }
        var b_2 : u32 = base_1 + tid_2;
        var _S46 : bool = b_2 < _S45;
        var v_3 : u32;
        if(_S46)
        {
            v_3 = scan_blocks_0[b_2];
        }
        else
        {
            v_3 = u32(0);
        }
        g_scan_0[tid_2] = v_3;
        group_scan_0(tid_2);
        if(_S46)
        {
            scan_blocks_0[b_2] = carry_0 + g_scan_0[tid_2] - v_3;
        }
        var total_0 : u32 = g_scan_0[i32(1023)];
        workgroupBarrier();
        var carry_1 : u32 = carry_0 + total_0;
        base_1 = base_1 + u32(1024);
        carry_0 = carry_1;
    }
    if(tid_2 == u32(0))
    {
        sort_0[params_0.chunk_count_0] = carry_0;
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn ingest_scan_add(@builtin(global_invocation_id) id_7 : vec3<u32>)
{
    var k_1 : u32 = id_7.x;
    if(k_1 < (params_0.chunk_count_0))
    {
        sort_0[k_1] = sort_0[k_1] + scan_blocks_0[k_1 / u32(1024)];
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn ingest_scatter(@builtin(global_invocation_id) id_8 : vec3<u32>)
{
    var _S47 : u32 = id_8.x;
    var _S48 : bool;
    if(_S47 >= (params_0.record_count_0))
    {
        _S48 = true;
    }
    else
    {
        var _S49 : bool = record_live_0(_S47);
        _S48 = !_S49;
    }
    if(_S48)
    {
        return;
    }
    var r_2 : Record_std430_0 = records_0[_S47];
    if((records_0[_S47].ids_0.w) == u32(0))
    {
        return;
    }
    var n_1 : u32 = params_0.chunk_count_0;
    var _S50 : u32 = r_2.ids_0.x;
    var at_0 : u32 = atomicAdd(&(counts_0[params_0.chunk_count_0 + _S50]), u32(1));
    sort_0[u32(2) * n_1 + u32(1) + sort_0[_S50] + at_0] = _S47;
    return;
}

fn record_before_0( a_1 : u32,  b_3 : u32) -> bool
{
    var _S51 : vec4<u32> = records_0[a_1].key_0;
    var _S52 : vec4<u32> = records_0[b_3].key_0;
    var q_1 : u32 = u32(0);
    loop
    {
        if(q_1 < u32(4))
        {
        }
        else
        {
            break;
        }
        var _S53 : u32 = q_1;
        var _S54 : u32 = q_1;
        if((_S51[q_1]) != (_S52[q_1]))
        {
            return (_S51[_S53]) < (_S52[_S54]);
        }
        q_1 = q_1 + u32(1);
    }
    return a_1 < b_3;
}

@compute
@workgroup_size(64, 1, 1)
fn ingest_merge(@builtin(global_invocation_id) id_9 : vec3<u32>)
{
    var b_4 : u32;
    var m_0 : u32;
    var k_2 : u32 = id_9.x;
    var n_2 : u32 = params_0.chunk_count_0;
    if(k_2 >= (params_0.chunk_count_0))
    {
        return;
    }
    var begin_0 : u32 = sort_0[k_2];
    var end_0 : u32 = sort_0[k_2 + u32(1)];
    if(sort_0[k_2] == sort_0[k_2 + u32(1)])
    {
        var _S55 : u32 = n_2 + u32(1) + k_2;
        if(sort_0[_S55] != u32(0))
        {
            sort_0[_S55] = u32(0);
        }
        return;
    }
    var _S56 : u32 = u32(2) * n_2 + u32(1);
    var a_2 : u32 = begin_0 + u32(1);
    loop
    {
        if(a_2 < end_0)
        {
        }
        else
        {
            break;
        }
        var v_4 : u32 = sort_0[_S56 + a_2];
        b_4 = a_2;
        loop
        {
            var _S57 : bool;
            if(b_4 > begin_0)
            {
                _S57 = record_before_0(v_4, sort_0[_S56 + b_4 - u32(1)]);
            }
            else
            {
                _S57 = false;
            }
            if(_S57)
            {
            }
            else
            {
                break;
            }
            var _S58 : u32 = _S56 + b_4;
            sort_0[_S58] = sort_0[_S58 - u32(1)];
            b_4 = b_4 - u32(1);
        }
        sort_0[_S56 + b_4] = v_4;
        a_2 = a_2 + u32(1);
    }
    a_2 = begin_0;
    b_4 = u32(0);
    loop
    {
        if(a_2 < end_0)
        {
        }
        else
        {
            break;
        }
        var r_3 : Record_std430_0 = records_0[sort_0[_S56 + a_2]];
        var q_2 : u32 = u32(0);
        loop
        {
            if(q_2 < b_4)
            {
            }
            else
            {
                m_0 = u32(4294967295);
                break;
            }
            if((manifolds_0[begin_0 + q_2].ids_0.y) == (r_3.ids_0.y))
            {
                m_0 = q_2;
                break;
            }
            q_2 = q_2 + u32(1);
        }
        if(m_0 == u32(4294967295))
        {
            manifolds_0[begin_0 + b_4] = r_3;
            b_4 = b_4 + u32(1);
            a_2 = a_2 + u32(1);
            continue;
        }
        var _S59 : u32 = begin_0 + m_0;
        var acc_0 : Record_0;
        acc_0.ids_0 = manifolds_0[_S59].ids_0;
        acc_0.point_0 = manifolds_0[_S59].point_0;
        acc_0.impulse_0 = manifolds_0[_S59].impulse_0;
        acc_0.other_0 = manifolds_0[_S59].other_0;
        acc_0.key_0 = manifolds_0[_S59].key_0;
        var w0_0 : f32 = acc_0.point_0.w;
        var w_0 : f32 = r_3.point_0.w;
        var total_1 : f32 = w0_0 + w_0;
        if(total_1 > 0.0f)
        {
            var _S60 : vec3<f32> = (acc_0.point_0.xyz * vec3<f32>(w0_0) + r_3.point_0.xyz * vec3<f32>(w_0)) / vec3<f32>(total_1);
            acc_0.point_0.x = _S60.x;
            acc_0.point_0.y = _S60.y;
            acc_0.point_0.z = _S60.z;
            acc_0.impulse_0[i32(3)] = (acc_0.impulse_0.w * w0_0 + r_3.impulse_0.w * w_0) / total_1;
        }
        var _S61 : vec3<f32> = acc_0.impulse_0.xyz + r_3.impulse_0.xyz;
        acc_0.impulse_0.x = _S61.x;
        acc_0.impulse_0.y = _S61.y;
        acc_0.impulse_0.z = _S61.z;
        acc_0.point_0[i32(3)] = total_1;
        manifolds_0[_S59].ids_0 = acc_0.ids_0;
        manifolds_0[_S59].point_0 = acc_0.point_0;
        manifolds_0[_S59].impulse_0 = acc_0.impulse_0;
        manifolds_0[_S59].other_0 = acc_0.other_0;
        manifolds_0[_S59].key_0 = acc_0.key_0;
        a_2 = a_2 + u32(1);
    }
    sort_0[n_2 + u32(1) + k_2] = b_4;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn ingest_any(@builtin(global_invocation_id) id_10 : vec3<u32>)
{
    var _S62 : u32 = id_10.x;
    var _S63 : bool;
    if(_S62 >= (params_0.record_count_0))
    {
        _S63 = true;
    }
    else
    {
        var _S64 : bool = record_live_0(_S62);
        _S63 = !_S64;
    }
    if(_S63)
    {
        return;
    }
    if((records_0[_S62].ids_0.w) != u32(0))
    {
        atomicStore(&(counts_0[u32(2) * params_0.chunk_count_0]), u32(1));
    }
    return;
}

fn gate_size_0( slot_1 : u32,  groups_0 : u32)
{
    var at_1 : u32 = u32(3) * (params_0.gate_0 + slot_1);
    gate_1[at_1] = groups_0;
    gate_1[at_1 + u32(1)] = u32(1);
    gate_1[at_1 + u32(2)] = u32(1);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn ingest_gate(@builtin(global_invocation_id) id_11 : vec3<u32>)
{
    var n_3 : u32 = params_0.chunk_count_0;
    var _S65 : u32 = u32(2) * params_0.chunk_count_0;
    var _S66 : u32 = atomicLoad(&(counts_0[_S65]));
    var any_0 : bool = _S66 != u32(0);
    atomicStore(&(counts_0[_S65]), u32(0));
    var state_0 : u32 = u32(3) * (params_0.gate_0 + u32(7));
    var _S67 : u32 = state_0 + u32(1);
    var streak_0 : u32 = gate_1[_S67];
    var zero_0 : bool;
    if(gate_1[state_0] != u32(0))
    {
        zero_0 = !any_0;
    }
    else
    {
        zero_0 = false;
    }
    var skip_0 : bool;
    if(zero_0)
    {
        skip_0 = streak_0 >= u32(2);
    }
    else
    {
        skip_0 = false;
    }
    var _S68 : u32;
    if(zero_0)
    {
        _S68 = min(streak_0 + u32(1), u32(2));
    }
    else
    {
        _S68 = u32(0);
    }
    gate_1[_S67] = _S68;
    var _S69 : i32;
    if(skip_0)
    {
        _S69 = i32(1);
    }
    else
    {
        _S69 = i32(0);
    }
    gate_1[state_0 + u32(2)] = u32(_S69);
    if(skip_0)
    {
        gate_1[u32(3) * params_0.gate_0] = u32(0);
        gate_1[u32(3) * (params_0.gate_0 + u32(1))] = u32(0);
    }
    if(skip_0)
    {
        _S68 = u32(0);
    }
    else
    {
        _S68 = (_S65 + u32(63)) / u32(64);
    }
    gate_size_0(u32(2), _S68);
    var live_records_2 : u32 = row_counts_0[i32(515)];
    if(skip_0)
    {
        _S68 = u32(0);
    }
    else
    {
        _S68 = (live_records_2 + u32(63)) / u32(64);
    }
    gate_size_0(u32(3), _S68);
    if(skip_0)
    {
        _S68 = u32(0);
    }
    else
    {
        _S68 = (n_3 + u32(1023)) / u32(1024);
    }
    gate_size_0(u32(4), _S68);
    if(skip_0)
    {
        _S69 = i32(0);
    }
    else
    {
        _S69 = i32(1);
    }
    gate_size_0(u32(5), u32(_S69));
    if(skip_0)
    {
        _S68 = u32(0);
    }
    else
    {
        _S68 = (n_3 + u32(63)) / u32(64);
    }
    gate_size_0(u32(6), _S68);
    return;
}

