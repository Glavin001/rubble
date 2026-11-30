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

@binding(5) @group(0) var<storage, read> counters_0 : array<u32>;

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

@binding(3) @group(0) var<storage, read> bodies_0 : array<EngineBody_std430_0>;

struct ColliderInfo_std430_0
{
    @align(16) a_0 : vec4<u32>,
    @align(16) b_0 : vec4<f32>,
};

@binding(6) @group(0) var<storage, read> collider_info_0 : array<ColliderInfo_std430_0>;

@binding(4) @group(0) var<storage, read> start_bodies_0 : array<EngineBody_std430_0>;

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
    var s_0 : EngineBody_std430_0 = start_bodies_0[body_0];
    return s_0.vel_sleep_0.xyz + cross(s_0.ang_vel_gen_0.xyz, p_0 - s_0.pos_inv_mass_0.xyz);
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
fn ingest_rows(@builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var i_2 : u32 = id_0.x;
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
    var _S7 : vec4<f32> = vec4<f32>(0.0f);
    none_0.point_0 = _S7;
    none_0.impulse_0 = _S7;
    none_0.other_0 = _S7;
    none_0.key_0 = vec4<u32>(vec4<i32>(i32(0)));
    records_0[base_0].ids_0 = none_0.ids_0;
    records_0[base_0].point_0 = none_0.point_0;
    records_0[base_0].impulse_0 = none_0.impulse_0;
    records_0[base_0].other_0 = none_0.other_0;
    records_0[base_0].key_0 = none_0.key_0;
    var _S8 : u32 = base_0 + u32(1);
    none_0.ids_0[i32(2)] = _S8;
    records_0[_S8].ids_0 = none_0.ids_0;
    records_0[_S8].point_0 = none_0.point_0;
    records_0[_S8].impulse_0 = none_0.impulse_0;
    records_0[_S8].other_0 = none_0.other_0;
    records_0[_S8].key_0 = none_0.key_0;
    var c_0 : EngineContactRow_std430_0 = contacts_0[params_0.row_offset_0 + i_2];
    if((c_0.ids_1.w) == u32(0))
    {
        return;
    }
    var n_0 : vec3<f32> = c_0.normal_pen_0.xyz;
    var jb_0 : vec3<f32> = (vec3<f32>(0) - (n_0 * vec3<f32>(c_0.t1_lambda_n_0.w) + c_0.t1_lambda_n_0.xyz * vec3<f32>(c_0.t2_lambda_t1_0.w) + c_0.t2_lambda_t1_0.xyz * vec3<f32>(c_0.kn_kt_lt2_c0t1_0.z))) * vec3<f32>(params_0.h_0);
    var _S9 : bool;
    if((all((jb_0 == vec3<f32>(0.0f)))))
    {
        _S9 = true;
    }
    else
    {
        _S9 = (any((isnan_1(jb_0))));
    }
    if(_S9)
    {
        _S9 = true;
    }
    else
    {
        _S9 = (any((isinf_1(jb_0))));
    }
    if(_S9)
    {
        return;
    }
    var _S10 : u32 = c_0.ids_1.x;
    var _S11 : u32 = c_0.ids_1.y;
    var _S12 : u32 = colliders_0[_S10].ids_2.x;
    var ba_0 : EngineBody_std430_0 = bodies_0[_S12];
    var _S13 : u32 = colliders_0[_S11].ids_2.x;
    var bb_0 : EngineBody_std430_0 = bodies_0[_S13];
    var _S14 : vec3<f32> = (ba_0.pos_inv_mass_0.xyz + rotate_q_0(ba_0.rot_0, c_0.anchor_a_0.xyz) + (bb_0.pos_inv_mass_0.xyz + rotate_q_0(bb_0.rot_0, c_0.anchor_b_0.xyz))) * vec3<f32>(0.5f);
    var _S15 : ColliderInfo_std430_0 = collider_info_0[_S10];
    var _S16 : ColliderInfo_std430_0 = collider_info_0[_S11];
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
        var _S17 : bool = side_0 == u32(0);
        var mine_0 : ColliderInfo_0;
        if(_S17)
        {
            mine_0.a_0 = _S15.a_0;
            mine_0.b_0 = _S15.b_0;
        }
        else
        {
            mine_0.a_0 = _S16.a_0;
            mine_0.b_0 = _S16.b_0;
        }
        var other_1 : ColliderInfo_0;
        if(_S17)
        {
            other_1.a_0 = _S16.a_0;
            other_1.b_0 = _S16.b_0;
        }
        else
        {
            other_1.a_0 = _S15.a_0;
            other_1.b_0 = _S15.b_0;
        }
        var mine_body_0 : u32;
        if(_S17)
        {
            mine_body_0 = _S12;
        }
        else
        {
            mine_body_0 = _S13;
        }
        var other_body_0 : u32;
        if(_S17)
        {
            other_body_0 = _S13;
        }
        else
        {
            other_body_0 = _S12;
        }
        var _S18 : ColliderInfo_0 = mine_0;
        var _S19 : u32 = mine_0.a_0.x;
        if(_S19 == u32(4294967295))
        {
            _S9 = true;
        }
        else
        {
            _S9 = (_S18.a_0.w) == u32(0);
        }
        var _S20 : bool;
        if(_S9)
        {
            _S20 = true;
        }
        else
        {
            _S20 = (other_1.a_0.z) == u32(0);
        }
        if(_S20)
        {
            side_0 = side_0 + u32(1);
            continue;
        }
        var j_0 : vec3<f32>;
        if(_S17)
        {
            j_0 = (vec3<f32>(0) - jb_0);
        }
        else
        {
            j_0 = jb_0;
        }
        var push_0 : vec3<f32>;
        if(_S17)
        {
            push_0 = (vec3<f32>(0) - n_0);
        }
        else
        {
            push_0 = n_0;
        }
        var _S21 : f32 = max(dot(point_velocity_0(other_1, other_body_0, _S14) - point_velocity_0(mine_0, mine_body_0, _S14), push_0), 0.0f);
        var r_0 : Record_0;
        var _S22 : ColliderInfo_0 = other_1;
        var _S23 : u32;
        if((other_1.a_0.z) == u32(2))
        {
            _S23 = _S22.a_0.y;
        }
        else
        {
            _S23 = u32(4294967295);
        }
        var _S24 : u32 = base_0 + side_0;
        r_0.ids_0 = vec4<u32>(_S19, _S23, _S24, u32(1));
        var jz_0 : vec3<f32> = to_zup_0(j_0);
        r_0.point_0 = vec4<f32>(to_zup_0(_S14), length(jz_0));
        r_0.impulse_0 = vec4<f32>(jz_0, _S21);
        r_0.other_0 = other_1.b_0;
        var _S25 : u32 = params_0.substep_0;
        var _S26 : u32;
        if(_S17)
        {
            _S26 = _S10;
        }
        else
        {
            _S26 = _S11;
        }
        var _S27 : u32;
        if(_S17)
        {
            _S27 = _S11;
        }
        else
        {
            _S27 = _S10;
        }
        r_0.key_0 = vec4<u32>(_S25, _S26, _S27, u32(2) * c_0.ids_1.z + side_0);
        records_0[_S24].ids_0 = r_0.ids_0;
        records_0[_S24].point_0 = r_0.point_0;
        records_0[_S24].impulse_0 = r_0.impulse_0;
        records_0[_S24].other_0 = r_0.other_0;
        records_0[_S24].key_0 = r_0.key_0;
        side_0 = side_0 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn ingest_clear(@builtin(global_invocation_id) id_1 : vec3<u32>)
{
    var _S28 : u32 = id_1.x;
    if(_S28 < (u32(2) * params_0.chunk_count_0))
    {
        atomicStore(&(counts_0[_S28]), u32(0));
    }
    return;
}

fn record_live_0( slot_0 : u32) -> bool
{
    var per_0 : u32 = u32(2) * params_0.max_rows_0;
    var _S29 : u32 = slot_0 % per_0;
    var _S30 : u32 = _S29 / u32(2);
    var _S31 : u32 = slot_0 / per_0;
    return _S30 < row_counts_0[_S31];
}

@compute
@workgroup_size(64, 1, 1)
fn ingest_count(@builtin(global_invocation_id) id_2 : vec3<u32>)
{
    var _S32 : u32 = id_2.x;
    var _S33 : bool;
    if(_S32 >= (params_0.record_count_0))
    {
        _S33 = true;
    }
    else
    {
        var _S34 : bool = record_live_0(_S32);
        _S33 = !_S34;
    }
    if(_S33)
    {
        return;
    }
    var r_1 : Record_std430_0 = records_0[_S32];
    if((records_0[_S32].ids_0.w) != u32(0))
    {
        var _S35 : u32 = atomicAdd(&(counts_0[r_1.ids_0.x]), u32(1));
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
    var _S36 : u32 = group_0.x;
    var k_0 : u32 = _S36 * u32(1024) + tid_1;
    var _S37 : bool = k_0 < (params_0.chunk_count_0);
    var v_2 : u32;
    if(_S37)
    {
        var _S38 : u32 = atomicLoad(&(counts_0[k_0]));
        v_2 = _S38;
    }
    else
    {
        v_2 = u32(0);
    }
    g_scan_0[tid_1] = v_2;
    group_scan_0(tid_1);
    if(_S37)
    {
        sort_0[k_0] = g_scan_0[tid_1] - v_2;
    }
    if(tid_1 == u32(1023))
    {
        scan_blocks_0[_S36] = g_scan_0[i32(1023)];
    }
    return;
}

@compute
@workgroup_size(1024, 1, 1)
fn ingest_scan_blocks(@builtin(local_invocation_id) thread_1 : vec3<u32>)
{
    var tid_2 : u32 = thread_1.x;
    var _S39 : u32 = (params_0.chunk_count_0 + u32(1023)) / u32(1024);
    var base_1 : u32 = u32(0);
    var carry_0 : u32 = u32(0);
    loop
    {
        if(base_1 < _S39)
        {
        }
        else
        {
            break;
        }
        var b_1 : u32 = base_1 + tid_2;
        var _S40 : bool = b_1 < _S39;
        var v_3 : u32;
        if(_S40)
        {
            v_3 = scan_blocks_0[b_1];
        }
        else
        {
            v_3 = u32(0);
        }
        g_scan_0[tid_2] = v_3;
        group_scan_0(tid_2);
        if(_S40)
        {
            scan_blocks_0[b_1] = carry_0 + g_scan_0[tid_2] - v_3;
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
fn ingest_scan_add(@builtin(global_invocation_id) id_3 : vec3<u32>)
{
    var k_1 : u32 = id_3.x;
    if(k_1 < (params_0.chunk_count_0))
    {
        sort_0[k_1] = sort_0[k_1] + scan_blocks_0[k_1 / u32(1024)];
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn ingest_scatter(@builtin(global_invocation_id) id_4 : vec3<u32>)
{
    var _S41 : u32 = id_4.x;
    var _S42 : bool;
    if(_S41 >= (params_0.record_count_0))
    {
        _S42 = true;
    }
    else
    {
        var _S43 : bool = record_live_0(_S41);
        _S42 = !_S43;
    }
    if(_S42)
    {
        return;
    }
    var r_2 : Record_std430_0 = records_0[_S41];
    if((records_0[_S41].ids_0.w) == u32(0))
    {
        return;
    }
    var n_1 : u32 = params_0.chunk_count_0;
    var _S44 : u32 = r_2.ids_0.x;
    var at_0 : u32 = atomicAdd(&(counts_0[params_0.chunk_count_0 + _S44]), u32(1));
    sort_0[u32(2) * n_1 + u32(1) + sort_0[_S44] + at_0] = _S41;
    return;
}

fn record_before_0( a_1 : u32,  b_2 : u32) -> bool
{
    var _S45 : vec4<u32> = records_0[a_1].key_0;
    var _S46 : vec4<u32> = records_0[b_2].key_0;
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
        var _S47 : u32 = q_1;
        var _S48 : u32 = q_1;
        if((_S45[q_1]) != (_S46[q_1]))
        {
            return (_S45[_S47]) < (_S46[_S48]);
        }
        q_1 = q_1 + u32(1);
    }
    return a_1 < b_2;
}

@compute
@workgroup_size(64, 1, 1)
fn ingest_merge(@builtin(global_invocation_id) id_5 : vec3<u32>)
{
    var b_3 : u32;
    var m_0 : u32;
    var k_2 : u32 = id_5.x;
    var n_2 : u32 = params_0.chunk_count_0;
    if(k_2 >= (params_0.chunk_count_0))
    {
        return;
    }
    var begin_0 : u32 = sort_0[k_2];
    var _S49 : u32 = sort_0[k_2 + u32(1)];
    var _S50 : u32 = u32(2) * n_2 + u32(1);
    var a_2 : u32 = sort_0[k_2] + u32(1);
    loop
    {
        if(a_2 < _S49)
        {
        }
        else
        {
            break;
        }
        var v_4 : u32 = sort_0[_S50 + a_2];
        b_3 = a_2;
        loop
        {
            var _S51 : bool;
            if(b_3 > begin_0)
            {
                _S51 = record_before_0(v_4, sort_0[_S50 + b_3 - u32(1)]);
            }
            else
            {
                _S51 = false;
            }
            if(_S51)
            {
            }
            else
            {
                break;
            }
            var _S52 : u32 = _S50 + b_3;
            sort_0[_S52] = sort_0[_S52 - u32(1)];
            b_3 = b_3 - u32(1);
        }
        sort_0[_S50 + b_3] = v_4;
        a_2 = a_2 + u32(1);
    }
    a_2 = begin_0;
    b_3 = u32(0);
    loop
    {
        if(a_2 < _S49)
        {
        }
        else
        {
            break;
        }
        var r_3 : Record_std430_0 = records_0[sort_0[_S50 + a_2]];
        var q_2 : u32 = u32(0);
        loop
        {
            if(q_2 < b_3)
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
            manifolds_0[begin_0 + b_3] = r_3;
            b_3 = b_3 + u32(1);
            a_2 = a_2 + u32(1);
            continue;
        }
        var _S53 : u32 = begin_0 + m_0;
        var acc_0 : Record_0;
        acc_0.ids_0 = manifolds_0[_S53].ids_0;
        acc_0.point_0 = manifolds_0[_S53].point_0;
        acc_0.impulse_0 = manifolds_0[_S53].impulse_0;
        acc_0.other_0 = manifolds_0[_S53].other_0;
        acc_0.key_0 = manifolds_0[_S53].key_0;
        var w0_0 : f32 = acc_0.point_0.w;
        var w_0 : f32 = r_3.point_0.w;
        var total_1 : f32 = w0_0 + w_0;
        if(total_1 > 0.0f)
        {
            var _S54 : vec3<f32> = (acc_0.point_0.xyz * vec3<f32>(w0_0) + r_3.point_0.xyz * vec3<f32>(w_0)) / vec3<f32>(total_1);
            acc_0.point_0.x = _S54.x;
            acc_0.point_0.y = _S54.y;
            acc_0.point_0.z = _S54.z;
            acc_0.impulse_0[i32(3)] = (acc_0.impulse_0.w * w0_0 + r_3.impulse_0.w * w_0) / total_1;
        }
        var _S55 : vec3<f32> = acc_0.impulse_0.xyz + r_3.impulse_0.xyz;
        acc_0.impulse_0.x = _S55.x;
        acc_0.impulse_0.y = _S55.y;
        acc_0.impulse_0.z = _S55.z;
        acc_0.point_0[i32(3)] = total_1;
        manifolds_0[_S53].ids_0 = acc_0.ids_0;
        manifolds_0[_S53].point_0 = acc_0.point_0;
        manifolds_0[_S53].impulse_0 = acc_0.impulse_0;
        manifolds_0[_S53].other_0 = acc_0.other_0;
        manifolds_0[_S53].key_0 = acc_0.key_0;
        a_2 = a_2 + u32(1);
    }
    sort_0[n_2 + u32(1) + k_2] = b_3;
    return;
}

var<workgroup> g_merge_begin_0 : array<u32, i32(64)>;

var<workgroup> g_merge_k_0 : array<u32, i32(64)>;

var<workgroup> g_merge_next_0 : u32;

fn merge_record_0( acc_1 : ptr<function, Record_std430_0>,  r_4 : ptr<function, Record_std430_0>) -> Record_0
{
    var _S56 : Record_0;
    _S56.ids_0 = (*acc_1).ids_0;
    _S56.point_0 = (*acc_1).point_0;
    _S56.impulse_0 = (*acc_1).impulse_0;
    _S56.other_0 = (*acc_1).other_0;
    _S56.key_0 = (*acc_1).key_0;
    var w0_1 : f32 = _S56.point_0.w;
    var _S57 : vec4<f32> = (*r_4).point_0;
    var w_1 : f32 = (*r_4).point_0.w;
    var total_2 : f32 = w0_1 + w_1;
    if(total_2 > 0.0f)
    {
        var _S58 : vec3<f32> = (_S56.point_0.xyz * vec3<f32>(w0_1) + _S57.xyz * vec3<f32>(w_1)) / vec3<f32>(total_2);
        _S56.point_0.x = _S58.x;
        _S56.point_0.y = _S58.y;
        _S56.point_0.z = _S58.z;
        _S56.impulse_0[i32(3)] = (_S56.impulse_0.w * w0_1 + (*r_4).impulse_0.w * w_1) / total_2;
    }
    var _S59 : vec3<f32> = _S56.impulse_0.xyz + (*r_4).impulse_0.xyz;
    _S56.impulse_0.x = _S59.x;
    _S56.impulse_0.y = _S59.y;
    _S56.impulse_0.z = _S59.z;
    _S56.point_0[i32(3)] = total_2;
    return _S56;
}

fn merge_record_1( acc_2 : Record_0,  r_5 : ptr<function, Record_std430_0>) -> Record_0
{
    var _S60 : Record_0 = acc_2;
    var w0_2 : f32 = _S60.point_0.w;
    var _S61 : vec4<f32> = (*r_5).point_0;
    var w_2 : f32 = (*r_5).point_0.w;
    var total_3 : f32 = w0_2 + w_2;
    if(total_3 > 0.0f)
    {
        var _S62 : vec3<f32> = (_S60.point_0.xyz * vec3<f32>(w0_2) + _S61.xyz * vec3<f32>(w_2)) / vec3<f32>(total_3);
        _S60.point_0.x = _S62.x;
        _S60.point_0.y = _S62.y;
        _S60.point_0.z = _S62.z;
        _S60.impulse_0[i32(3)] = (_S60.impulse_0.w * w0_2 + (*r_5).impulse_0.w * w_2) / total_3;
    }
    var _S63 : vec3<f32> = _S60.impulse_0.xyz + (*r_5).impulse_0.xyz;
    _S60.impulse_0.x = _S63.x;
    _S60.impulse_0.y = _S63.y;
    _S60.impulse_0.z = _S63.z;
    _S60.point_0[i32(3)] = total_3;
    return _S60;
}

fn merge_serial_0( k_3 : u32,  begin_1 : u32,  end_0 : u32)
{
    var b_4 : u32;
    var m_1 : u32;
    var n_3 : u32 = params_0.chunk_count_0;
    var _S64 : u32 = u32(2) * params_0.chunk_count_0 + u32(1);
    var a_3 : u32 = begin_1 + u32(1);
    loop
    {
        if(a_3 < end_0)
        {
        }
        else
        {
            break;
        }
        var v_5 : u32 = sort_0[_S64 + a_3];
        b_4 = a_3;
        loop
        {
            var _S65 : bool;
            if(b_4 > begin_1)
            {
                _S65 = record_before_0(v_5, sort_0[_S64 + b_4 - u32(1)]);
            }
            else
            {
                _S65 = false;
            }
            if(_S65)
            {
            }
            else
            {
                break;
            }
            var _S66 : u32 = _S64 + b_4;
            sort_0[_S66] = sort_0[_S66 - u32(1)];
            b_4 = b_4 - u32(1);
        }
        sort_0[_S64 + b_4] = v_5;
        a_3 = a_3 + u32(1);
    }
    a_3 = begin_1;
    b_4 = u32(0);
    loop
    {
        if(a_3 < end_0)
        {
        }
        else
        {
            break;
        }
        var _S67 : Record_std430_0 = records_0[sort_0[_S64 + a_3]];
        var q_3 : u32 = u32(0);
        loop
        {
            if(q_3 < b_4)
            {
            }
            else
            {
                m_1 = u32(4294967295);
                break;
            }
            if((manifolds_0[begin_1 + q_3].ids_0.y) == (_S67.ids_0.y))
            {
                m_1 = q_3;
                break;
            }
            q_3 = q_3 + u32(1);
        }
        if(m_1 == u32(4294967295))
        {
            manifolds_0[begin_1 + b_4] = _S67;
            b_4 = b_4 + u32(1);
            a_3 = a_3 + u32(1);
            continue;
        }
        var _S68 : u32 = begin_1 + m_1;
        var _S69 : Record_std430_0 = manifolds_0[_S68];
        var _S70 : Record_0 = merge_record_0(&(_S69), &(_S67));
        manifolds_0[_S68].ids_0 = _S70.ids_0;
        manifolds_0[_S68].point_0 = _S70.point_0;
        manifolds_0[_S68].impulse_0 = _S70.impulse_0;
        manifolds_0[_S68].other_0 = _S70.other_0;
        manifolds_0[_S68].key_0 = _S70.key_0;
        a_3 = a_3 + u32(1);
    }
    sort_0[n_3 + u32(1) + k_3] = b_4;
    return;
}

var<workgroup> g_batch_chunk_0 : array<u32, i32(64)>;

var<workgroup> g_batch_start_0 : array<u32, i32(64)>;

var<workgroup> g_batch_n_0 : u32;

var<workgroup> g_batch_total_0 : u32;

var<workgroup> g_merge_u_n_0 : u32;

fn merge_uniform_n_0( value_0 : u32,  tid_3 : u32) -> u32
{
    if(tid_3 == u32(0))
    {
        g_merge_u_n_0 = value_0;
    }
    var _S71 : u32 = (workgroupUniformLoad(&((g_merge_u_n_0))));
    return _S71;
}

var<workgroup> g_merge_u_total_0 : u32;

fn merge_uniform_total_0( value_1 : u32,  tid_4 : u32) -> u32
{
    if(tid_4 == u32(0))
    {
        g_merge_u_total_0 = value_1;
    }
    var _S72 : u32 = (workgroupUniformLoad(&((g_merge_u_total_0))));
    return _S72;
}

fn batch_owner_0( t_1 : u32,  batch_n_0 : u32) -> u32
{
    var hi_0 : u32 = batch_n_0;
    var lo_0 : u32 = u32(0);
    var step_1 : u32 = u32(0);
    loop
    {
        var _S73 : bool;
        if(step_1 < u32(8))
        {
            _S73 = (hi_0 - lo_0) > u32(1);
        }
        else
        {
            _S73 = false;
        }
        if(_S73)
        {
        }
        else
        {
            break;
        }
        var mid_0 : u32 = (lo_0 + hi_0) / u32(2);
        if((g_batch_start_0[mid_0]) <= t_1)
        {
            lo_0 = mid_0;
        }
        else
        {
            hi_0 = mid_0;
        }
        step_1 = step_1 + u32(1);
    }
    return lo_0;
}

var<workgroup> g_tile_slot_0 : array<u32, i32(320)>;

var<workgroup> g_tile_key_0 : array<vec4<u32>, i32(320)>;

var<workgroup> g_tile_other_0 : array<u32, i32(320)>;

fn tile_before_0( a_4 : u32,  b_5 : u32) -> bool
{
    var _S74 : vec4<u32> = g_tile_key_0[a_4];
    var _S75 : vec4<u32> = g_tile_key_0[b_5];
    var q_4 : u32 = u32(0);
    loop
    {
        if(q_4 < u32(4))
        {
        }
        else
        {
            break;
        }
        var _S76 : u32 = q_4;
        var _S77 : u32 = q_4;
        if((_S74[q_4]) != (_S75[q_4]))
        {
            return (_S74[_S76]) < (_S75[_S77]);
        }
        q_4 = q_4 + u32(1);
    }
    return (g_tile_slot_0[a_4]) < (g_tile_slot_0[b_5]);
}

var<workgroup> g_tile_perm_0 : array<u32, i32(320)>;

var<workgroup> g_tile_first_0 : array<u32, i32(320)>;

@compute
@workgroup_size(256, 1, 1)
fn ingest_merge_tile(@builtin(local_invocation_id) thread_2 : vec3<u32>, @builtin(workgroup_id) group_1 : vec3<u32>)
{
    var q_5 : u32;
    var q_6 : u32;
    var tid_5 : u32 = thread_2.x;
    var n_4 : u32 = params_0.chunk_count_0;
    var _S78 : u32 = u32(2) * params_0.chunk_count_0 + u32(1);
    var base_2 : u32 = group_1.x * u32(64);
    var c_1 : u32 = base_2 + tid_5;
    var round_0 : u32;
    if(tid_5 < u32(64))
    {
        if(c_1 < n_4)
        {
            var k_own_0 : u32 = sort_0[c_1 + u32(1)] - sort_0[c_1];
            g_merge_begin_0[tid_5] = sort_0[c_1];
            if(k_own_0 == u32(0))
            {
                sort_0[n_4 + u32(1) + c_1] = u32(0);
            }
            round_0 = k_own_0;
        }
        else
        {
            round_0 = u32(0);
        }
        g_merge_k_0[tid_5] = round_0;
    }
    var _S79 : bool = tid_5 == u32(0);
    if(_S79)
    {
        g_merge_next_0 = u32(0);
    }
    workgroupBarrier();
    round_0 = u32(0);
    loop
    {
        if(round_0 <= u32(64))
        {
        }
        else
        {
            break;
        }
        var t_2 : u32;
        var u_1 : u32;
        var place_0 : u32;
        var t_3 : u32;
        var m_2 : u32;
        var _S80 : bool;
        if(_S79)
        {
            t_2 = g_merge_next_0;
            u_1 = u32(0);
            place_0 = u32(0);
            loop
            {
                if(t_2 < u32(64))
                {
                }
                else
                {
                    t_3 = t_2;
                    break;
                }
                var k_4 : u32 = g_merge_k_0[t_2];
                if((g_merge_k_0[t_2]) == u32(0))
                {
                    t_2 = t_2 + u32(1);
                    continue;
                }
                if(k_4 > u32(320))
                {
                    _S80 = u_1 == u32(0);
                }
                else
                {
                    _S80 = false;
                }
                if(_S80)
                {
                    merge_serial_0(base_2 + t_2, g_merge_begin_0[t_2], g_merge_begin_0[t_2] + k_4);
                    t_3 = t_2 + u32(1);
                    break;
                }
                var _S81 : u32 = place_0 + k_4;
                if(_S81 > u32(320))
                {
                    t_3 = t_2;
                    break;
                }
                g_batch_chunk_0[u_1] = t_2;
                g_batch_start_0[u_1] = place_0;
                var _S82 : u32 = u_1 + u32(1);
                t_2 = t_2 + u32(1);
                u_1 = _S82;
                place_0 = _S81;
            }
            g_merge_next_0 = t_3;
            if(t_3 >= u32(64))
            {
                _S80 = u_1 == u32(0);
            }
            else
            {
                _S80 = false;
            }
            var _S83 : bool;
            if(_S80)
            {
                _S83 = place_0 == u32(0);
            }
            else
            {
                _S83 = false;
            }
            if(_S83)
            {
                m_2 = u32(4294967295);
            }
            else
            {
                m_2 = u_1;
            }
            g_batch_n_0 = m_2;
            g_batch_total_0 = place_0;
        }
        workgroupBarrier();
        var batch_n_1 : u32 = merge_uniform_n_0(g_batch_n_0, tid_5);
        if(batch_n_1 == u32(4294967295))
        {
            break;
        }
        var _S84 : u32 = merge_uniform_total_0(g_batch_total_0, tid_5);
        t_2 = tid_5;
        loop
        {
            if(t_2 < _S84)
            {
            }
            else
            {
                break;
            }
            var j_1 : u32 = batch_owner_0(t_2, batch_n_1);
            g_tile_slot_0[t_2] = sort_0[_S78 + g_merge_begin_0[g_batch_chunk_0[j_1]] + t_2 - g_batch_start_0[j_1]];
            g_tile_key_0[t_2] = records_0[sort_0[_S78 + g_merge_begin_0[g_batch_chunk_0[j_1]] + t_2 - g_batch_start_0[j_1]]].key_0;
            g_tile_other_0[t_2] = records_0[sort_0[_S78 + g_merge_begin_0[g_batch_chunk_0[j_1]] + t_2 - g_batch_start_0[j_1]]].ids_0.y;
            t_2 = t_2 + u32(256);
        }
        workgroupBarrier();
        t_3 = tid_5;
        loop
        {
            if(t_3 < _S84)
            {
            }
            else
            {
                break;
            }
            var j_2 : u32 = batch_owner_0(t_3, batch_n_1);
            var own_0 : u32 = g_batch_chunk_0[j_2];
            var s0_0 : u32 = g_batch_start_0[j_2];
            var _S85 : u32 = g_merge_k_0[g_batch_chunk_0[j_2]];
            u_1 = g_batch_start_0[j_2];
            place_0 = u32(0);
            loop
            {
                if(u_1 < (s0_0 + _S85))
                {
                }
                else
                {
                    break;
                }
                if(u_1 != t_3)
                {
                    _S80 = tile_before_0(u_1, t_3);
                }
                else
                {
                    _S80 = false;
                }
                if(_S80)
                {
                    place_0 = place_0 + u32(1);
                }
                u_1 = u_1 + u32(1);
            }
            g_tile_perm_0[s0_0 + place_0] = t_3;
            sort_0[_S78 + g_merge_begin_0[own_0] + place_0] = g_tile_slot_0[t_3];
            t_3 = t_3 + u32(256);
        }
        workgroupBarrier();
        u_1 = tid_5;
        loop
        {
            if(u_1 < _S84)
            {
            }
            else
            {
                break;
            }
            var _S86 : u32 = g_tile_other_0[g_tile_perm_0[u_1]];
            q_5 = g_batch_start_0[batch_owner_0(u_1, batch_n_1)];
            loop
            {
                if(q_5 < u_1)
                {
                }
                else
                {
                    place_0 = u32(1);
                    break;
                }
                if((g_tile_other_0[g_tile_perm_0[q_5]]) == _S86)
                {
                    place_0 = u32(0);
                    break;
                }
                q_5 = q_5 + u32(1);
            }
            g_tile_first_0[u_1] = place_0;
            u_1 = u_1 + u32(256);
        }
        workgroupBarrier();
        place_0 = tid_5;
        loop
        {
            if(place_0 < _S84)
            {
            }
            else
            {
                break;
            }
            if((g_tile_first_0[place_0]) == u32(0))
            {
                place_0 = place_0 + u32(256);
                continue;
            }
            var j_3 : u32 = batch_owner_0(place_0, batch_n_1);
            var own_1 : u32 = g_batch_chunk_0[j_3];
            var _S87 : u32 = g_batch_start_0[j_3] + g_merge_k_0[g_batch_chunk_0[j_3]];
            q_5 = g_batch_start_0[j_3];
            m_2 = u32(0);
            loop
            {
                if(q_5 < place_0)
                {
                }
                else
                {
                    break;
                }
                var m_3 : u32 = m_2 + g_tile_first_0[q_5];
                q_5 = q_5 + u32(1);
                m_2 = m_3;
            }
            var _S88 : u32 = g_tile_other_0[g_tile_perm_0[place_0]];
            var _S89 : u32 = place_0 + u32(1);
            var acc_3 : Record_0;
            acc_3.ids_0 = records_0[g_tile_slot_0[g_tile_perm_0[place_0]]].ids_0;
            acc_3.point_0 = records_0[g_tile_slot_0[g_tile_perm_0[place_0]]].point_0;
            acc_3.impulse_0 = records_0[g_tile_slot_0[g_tile_perm_0[place_0]]].impulse_0;
            acc_3.other_0 = records_0[g_tile_slot_0[g_tile_perm_0[place_0]]].other_0;
            acc_3.key_0 = records_0[g_tile_slot_0[g_tile_perm_0[place_0]]].key_0;
            q_6 = _S89;
            loop
            {
                if(q_6 < _S87)
                {
                }
                else
                {
                    break;
                }
                var at_1 : u32 = g_tile_perm_0[q_6];
                if((g_tile_other_0[g_tile_perm_0[q_6]]) == _S88)
                {
                    var _S90 : Record_std430_0 = records_0[g_tile_slot_0[at_1]];
                    var _S91 : Record_0 = merge_record_1(acc_3, &(_S90));
                    acc_3 = _S91;
                }
                q_6 = q_6 + u32(1);
            }
            manifolds_0[g_merge_begin_0[own_1] + m_2].ids_0 = acc_3.ids_0;
            manifolds_0[g_merge_begin_0[own_1] + m_2].point_0 = acc_3.point_0;
            manifolds_0[g_merge_begin_0[own_1] + m_2].impulse_0 = acc_3.impulse_0;
            manifolds_0[g_merge_begin_0[own_1] + m_2].other_0 = acc_3.other_0;
            manifolds_0[g_merge_begin_0[own_1] + m_2].key_0 = acc_3.key_0;
            place_0 = place_0 + u32(256);
        }
        m_2 = tid_5;
        loop
        {
            if(m_2 < batch_n_1)
            {
            }
            else
            {
                break;
            }
            var own_2 : u32 = g_batch_chunk_0[m_2];
            var s0_1 : u32 = g_batch_start_0[m_2];
            q_5 = g_batch_start_0[m_2];
            q_6 = u32(0);
            loop
            {
                if(q_5 < (s0_1 + g_merge_k_0[own_2]))
                {
                }
                else
                {
                    break;
                }
                var count_0 : u32 = q_6 + g_tile_first_0[q_5];
                q_5 = q_5 + u32(1);
                q_6 = count_0;
            }
            sort_0[n_4 + u32(1) + base_2 + own_2] = q_6;
            m_2 = m_2 + u32(256);
        }
        workgroupBarrier();
        round_0 = round_0 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn ingest_any(@builtin(global_invocation_id) id_6 : vec3<u32>)
{
    var _S92 : u32 = id_6.x;
    var _S93 : bool;
    if(_S92 >= (params_0.record_count_0))
    {
        _S93 = true;
    }
    else
    {
        var _S94 : bool = record_live_0(_S92);
        _S93 = !_S94;
    }
    if(_S93)
    {
        return;
    }
    if((records_0[_S92].ids_0.w) != u32(0))
    {
        atomicStore(&(counts_0[u32(2) * params_0.chunk_count_0]), u32(1));
    }
    return;
}

fn gate_size_0( slot_1 : u32,  groups_0 : u32)
{
    var at_2 : u32 = u32(3) * (params_0.gate_0 + slot_1);
    gate_1[at_2] = groups_0;
    gate_1[at_2 + u32(1)] = u32(1);
    gate_1[at_2 + u32(2)] = u32(1);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn ingest_gate(@builtin(global_invocation_id) id_7 : vec3<u32>)
{
    var n_5 : u32 = params_0.chunk_count_0;
    var _S95 : u32 = u32(2) * params_0.chunk_count_0;
    var _S96 : u32 = atomicLoad(&(counts_0[_S95]));
    var any_0 : bool = _S96 != u32(0);
    atomicStore(&(counts_0[_S95]), u32(0));
    var state_0 : u32 = u32(3) * (params_0.gate_0 + u32(7));
    var _S97 : u32 = state_0 + u32(1);
    var streak_0 : u32 = gate_1[_S97];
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
    var _S98 : u32;
    if(zero_0)
    {
        _S98 = min(streak_0 + u32(1), u32(2));
    }
    else
    {
        _S98 = u32(0);
    }
    gate_1[_S97] = _S98;
    var _S99 : i32;
    if(skip_0)
    {
        _S99 = i32(1);
    }
    else
    {
        _S99 = i32(0);
    }
    gate_1[state_0 + u32(2)] = u32(_S99);
    if(skip_0)
    {
        gate_1[u32(3) * params_0.gate_0] = u32(0);
        gate_1[u32(3) * (params_0.gate_0 + u32(1))] = u32(0);
    }
    if(skip_0)
    {
        _S98 = u32(0);
    }
    else
    {
        _S98 = (_S95 + u32(63)) / u32(64);
    }
    gate_size_0(u32(2), _S98);
    if(skip_0)
    {
        _S98 = u32(0);
    }
    else
    {
        _S98 = (params_0.record_count_0 + u32(63)) / u32(64);
    }
    gate_size_0(u32(3), _S98);
    if(skip_0)
    {
        _S98 = u32(0);
    }
    else
    {
        _S98 = (n_5 + u32(1023)) / u32(1024);
    }
    gate_size_0(u32(4), _S98);
    if(skip_0)
    {
        _S99 = i32(0);
    }
    else
    {
        _S99 = i32(1);
    }
    gate_size_0(u32(5), u32(_S99));
    if(skip_0)
    {
        _S98 = u32(0);
    }
    else
    {
        _S98 = (n_5 + u32(63)) / u32(64);
    }
    gate_size_0(u32(6), _S98);
    return;
}

