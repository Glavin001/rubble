#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
struct FractureParams_0
{
    uint chunk_count_0;
    uint bond_count_0;
    uint body_count_0;
    uint max_bodies_0;
    uint step_0;
    uint pool_cap_0;
    uint impact_peak_0;
    uint parity_0;
    float dt_0;
    float band_0;
    float scale_m_0;
    float scale_s_0;
    float scale_j_0;
    float strike_speed_0;
    uint shot_count_0;
    uint chunk_used_0;
    uint bond_used_0;
    uint ev_broken_cap_0;
    uint ev_moved_cap_0;
    uint ev_frames_cap_0;
    uint load_model_0;
    uint strike_model_0;
    uint fracture_work_0;
    uint sweeps_0;
    float gx_0;
    float gy_0;
    float gz_0;
    float lp_c1_0;
    float lp_c2_0;
    uint ext_chunks_0;
    uint ext_adj_0;
    uint ext_mat_0;
    float lp_scale_0;
    uint cs_sweeps_0;
    uint cs_row_cap_0;
    float cs_c1_0;
    float cs_c2_0;
    uint cs_row_offset_0;
    uint ext_sides_0;
    float strike_radius_0;
    uint gi_mode_0;
    float gi_scale_0;
    uint gi_sweeps_0;
    uint gi_pad_0;
};

struct Record_natural_0
{
    packed_uint4 ids_0;
    packed_float4 point_0;
    packed_float4 impulse_0;
    packed_float4 other_0;
    packed_uint4 key_0;
};

struct ScanParams_0
{
    uint n_0;
    uint in_base_0;
    uint out_base_0;
    uint block_base_0;
};

struct ViewParams_0
{
    uint mode_0;
    uint shot_count_1;
    uint impactor_base_0;
    uint pad0_0;
    float rest_speed_0;
    float pad1_0;
    float pad2_0;
    float pad3_0;
};

struct CrushParams_0
{
    uint enabled_0;
    uint mode_1;
    uint fragments_0;
    uint pool_size_0;
    uint max_events_0;
    uint t_bonds_0;
    uint t_adj_0;
    uint t_list_0;
    uint t_pool_0;
    uint r_bill_0;
    uint r_shot_0;
    uint r_events_0;
    float park_y_0;
    float park_step_0;
    uint flow_0;
    uint t_normal_0;
    uint r_flow_0;
    uint r_blast_0;
    uint particle_ccd_0;
    uint r_virial_0;
    uint bond_virial_0;
    float pad1_1;
};

struct KernelContext_0
{
    FractureParams_0 constant* params_0;
    atomic<uint> device* atom_0;
    uint device* work_0;
    uint device* sort_0;
    packed_float4 device* loads_0;
    packed_float4 device* frames_0;
    packed_float4 device* bodies_0;
    packed_float4 device* chunks_0;
    Record_natural_0 device* manifolds_0;
    packed_uint4 device* bonds_0;
    uint device* args_0;
    uint device* info_0;
    ScanParams_0 constant* scan_0;
    packed_float4 device* parts_0;
    packed_float4 device* colliders_0;
    packed_uint4 device* collider_info_0;
    packed_float4 device* view_chunks_0;
    ViewParams_0 constant* view_0;
    packed_float4 device* objects_0;
    uint device* shot_bodies_0;
    float device* lines_0;
    packed_float4 device* geometry_0;
    packed_float4 device* shots_0;
    packed_float4 device* lp_0;
    packed_float4 device* ext_0;
    packed_float4 device* engine_contacts_0;
    CrushParams_0 constant* crush_0;
    packed_float4 device* crush_rw_0;
    packed_float4 device* crush_tab_0;
    array<uint, int(1024)> threadgroup* g_scan_0;
    array<float, int(64)> threadgroup* g_il_best_0;
    array<float, int(256)> threadgroup* g_gi_x_0;
    array<float, int(256)> threadgroup* g_gi_m_0;
    array<uint, int(1280)> threadgroup* g_gi_lo_0;
    array<uint, int(1280)> threadgroup* g_gi_hi_0;
};

uint lp_body_0(uint b_0, KernelContext_0 thread* kernelContext_0)
{
    return 22U * kernelContext_0->params_0->chunk_count_0 + 7U * b_0;
}

float il_t_in_0(uint b_1, KernelContext_0 thread* kernelContext_1)
{
    uint _S1 = lp_body_0(b_1, kernelContext_1);
    return (float4(*(kernelContext_1->lp_0+(_S1 + 5U))) ).w;
}

uint a_sums_0(KernelContext_0 thread* kernelContext_2)
{
    return 3U * kernelContext_2->params_0->chunk_count_0;
}

uint a_dirty_0(KernelContext_0 thread* kernelContext_3)
{
    uint _S2 = a_sums_0(kernelContext_3);
    return _S2 + 20U * kernelContext_3->params_0->chunk_count_0;
}

uint a_best_count_0(KernelContext_0 thread* kernelContext_4)
{
    uint _S3 = a_dirty_0(kernelContext_4);
    return _S3 + kernelContext_4->params_0->body_count_0;
}

uint a_best_root_0(KernelContext_0 thread* kernelContext_5)
{
    uint _S4 = a_best_count_0(kernelContext_5);
    return _S4 + kernelContext_5->params_0->body_count_0;
}

uint a_counters_0(KernelContext_0 thread* kernelContext_6)
{
    uint _S5 = a_best_root_0(kernelContext_6);
    return _S5 + kernelContext_6->params_0->body_count_0;
}

uint a_strike_0(KernelContext_0 thread* kernelContext_7)
{
    uint _S6 = a_counters_0(kernelContext_7);
    return _S6 + 26U;
}

float il_t_in_1(uint b_2, KernelContext_0 thread* kernelContext_8)
{
    uint _S7 = a_strike_0(kernelContext_8);
    uint _S8 = atomic_load_explicit(kernelContext_8->atom_0+(_S7 + 9U * b_2 + 6U), memory_order_relaxed);
    return (as_type<float>((_S8)));
}

uint w_body_0()
{
    return 0U;
}

uint body_of_0(uint c_0, KernelContext_0 thread* kernelContext_9)
{
    return *(kernelContext_9->work_0+(w_body_0() + c_0));
}

uint a_first_0(uint shot_0, KernelContext_0 thread* kernelContext_10)
{
    uint _S9 = a_strike_0(kernelContext_10);
    return _S9 + 29U * kernelContext_10->params_0->body_count_0 + shot_0;
}

uint a_il_cursor_0(KernelContext_0 thread* kernelContext_11)
{
    uint _S10 = a_first_0(0U, kernelContext_11);
    return _S10 + 1024U;
}

uint a_cs_0(uint b_3, KernelContext_0 thread* kernelContext_12)
{
    uint _S11 = a_il_cursor_0(kernelContext_12);
    return _S11 + 1U + 12U * b_3;
}

bool cs_struck_0(uint b_4, KernelContext_0 thread* kernelContext_13)
{
    bool _S12;
    if(b_4 < (kernelContext_13->params_0->body_count_0))
    {
        uint _S13 = a_cs_0(b_4, kernelContext_13);
        uint _S14 = atomic_load_explicit(kernelContext_13->atom_0+(_S13 + 1U), memory_order_relaxed);
        _S12 = _S14 != 0U;
    }
    else
    {
        _S12 = false;
    }
    return _S12;
}

bool il_struck_0(uint b_5, KernelContext_0 thread* kernelContext_14)
{
    bool _S15 = cs_struck_0(b_5, kernelContext_14);
    return _S15;
}

void il_path_0(uint b_6, float3 thread* contact_0, float3 thread* d_0, float thread* speed_0, KernelContext_0 thread* kernelContext_15)
{
    uint _S16 = lp_body_0(b_6, kernelContext_15);
    *contact_0 = (float4(*(kernelContext_15->lp_0+(_S16 + 2U))) ).xyz;
    float4 _S17 = float4(*(kernelContext_15->lp_0+(_S16 + 3U))) ;
    *d_0 = _S17.xyz;
    *speed_0 = _S17.w;
    return;
}

struct IlStriker_0
{
    uint body_0;
    float bound_0;
    float radius_0;
    float mass_0;
    float m_eff_0;
    float modulus_0;
    uint launch_0;
};

IlStriker_0 il_striker_0(uint b_7, KernelContext_0 thread* kernelContext_16)
{
    uint _S18 = lp_body_0(b_7, kernelContext_16);
    float4 _S19 = float4(*(kernelContext_16->lp_0+(_S18 + 4U))) ;
    float4 _S20 = float4(*(kernelContext_16->lp_0+(_S18 + 5U))) ;
    thread IlStriker_0 s_0;
    (&s_0)->body_0 = (as_type<uint>((_S19.w)));
    float _S21 = _S19.y;
    (&s_0)->bound_0 = 1.00999999046325684f * _S21 + 0.00100000004749745f;
    (&s_0)->radius_0 = _S21;
    (&s_0)->mass_0 = _S20.z;
    (&s_0)->m_eff_0 = _S19.x;
    (&s_0)->modulus_0 = _S19.z;
    (&s_0)->launch_0 = (as_type<uint>(((float4(*(kernelContext_16->lp_0+(_S18 + 6U))) ).y)));
    return s_0;
}

struct Quat_0
{
    float w_0;
    float x_0;
    float y_0;
    float z_0;
};

Quat_0 quat_of_0(float4 q_0)
{
    thread Quat_0 r_0;
    (&r_0)->x_0 = q_0.x;
    (&r_0)->y_0 = q_0.y;
    (&r_0)->z_0 = q_0.z;
    (&r_0)->w_0 = q_0.w;
    return r_0;
}

Quat_0 conj_0(const Quat_0 thread* q_1)
{
    thread Quat_0 c_1;
    (&c_1)->w_0 = q_1->w_0;
    (&c_1)->x_0 = - q_1->x_0;
    (&c_1)->y_0 = - q_1->y_0;
    (&c_1)->z_0 = - q_1->z_0;
    return c_1;
}

Quat_0 quat_mul_0(const Quat_0 thread* a_0, const Quat_0 thread* o_0)
{
    thread Quat_0 r_1;
    (&r_1)->w_0 = a_0->w_0 * o_0->w_0 - a_0->x_0 * o_0->x_0 - a_0->y_0 * o_0->y_0 - a_0->z_0 * o_0->z_0;
    (&r_1)->x_0 = a_0->w_0 * o_0->x_0 + a_0->x_0 * o_0->w_0 + a_0->y_0 * o_0->z_0 - a_0->z_0 * o_0->y_0;
    (&r_1)->y_0 = a_0->w_0 * o_0->y_0 - a_0->x_0 * o_0->z_0 + a_0->y_0 * o_0->w_0 + a_0->z_0 * o_0->x_0;
    (&r_1)->z_0 = a_0->w_0 * o_0->z_0 + a_0->x_0 * o_0->y_0 - a_0->y_0 * o_0->x_0 + a_0->z_0 * o_0->w_0;
    return r_1;
}

Quat_0 normalized_0(const Quat_0 thread* q_2)
{
    float n_1 = sqrt(q_2->w_0 * q_2->w_0 + q_2->x_0 * q_2->x_0 + q_2->y_0 * q_2->y_0 + q_2->z_0 * q_2->z_0);
    thread Quat_0 r_2;
    (&r_2)->w_0 = q_2->w_0 / n_1;
    (&r_2)->x_0 = q_2->x_0 / n_1;
    (&r_2)->y_0 = q_2->y_0 / n_1;
    (&r_2)->z_0 = q_2->z_0 / n_1;
    return r_2;
}

Quat_0 rot_from_rubble_0(const Quat_0 thread* q_3)
{
    thread Quat_0 axes_0;
    (&axes_0)->w_0 = 0.70710676908493042f;
    (&axes_0)->x_0 = 0.70710676908493042f;
    (&axes_0)->y_0 = 0.0f;
    (&axes_0)->z_0 = 0.0f;
    thread Quat_0 _S22 = axes_0;
    Quat_0 _S23 = quat_mul_0(&_S22, q_3);
    thread Quat_0 _S24 = _S23;
    Quat_0 _S25 = normalized_0(&_S24);
    return _S25;
}

float3 from_rubble_0(float3 v_0)
{
    return float3(v_0.x, - v_0.z, v_0.y);
}

float3 rotate_0(const Quat_0 thread* q_4, float3 v_1)
{
    float3 qv_0 = float3(q_4->x_0, q_4->y_0, q_4->z_0);
    float3 t_0 = cross(qv_0, v_1) * float3(2.0f) ;
    return v_1 + t_0 * float3(q_4->w_0)  + cross(qv_0, t_0);
}

void structure_pose_0(uint slot_0, uint b_8, Quat_0 thread* q_5, float3 thread* origin_0, KernelContext_0 thread* kernelContext_17)
{
    uint _S26 = 2U * slot_0;
    thread Quat_0 _S27 = quat_of_0(float4(*(kernelContext_17->frames_0+(_S26 + 1U))) );
    Quat_0 _S28 = conj_0(&_S27);
    float3 com_0 = (float4(*(kernelContext_17->frames_0+_S26)) ).xyz;
    thread Quat_0 _S29 = quat_of_0(float4(*(kernelContext_17->bodies_0+(b_8 + 1U))) );
    Quat_0 _S30 = rot_from_rubble_0(&_S29);
    thread Quat_0 _S31 = _S30;
    thread Quat_0 _S32 = _S28;
    Quat_0 _S33 = quat_mul_0(&_S31, &_S32);
    thread Quat_0 _S34 = _S33;
    Quat_0 _S35 = normalized_0(&_S34);
    *q_5 = _S35;
    float3 _S36 = from_rubble_0((float4(*(kernelContext_17->bodies_0+b_8)) ).xyz);
    thread Quat_0 _S37 = _S35;
    float3 _S38 = rotate_0(&_S37, com_0);
    *origin_0 = _S36 - _S38;
    return;
}

float3 chunk_box_world_0(uint k_0, Quat_0 thread* q_6, KernelContext_0 thread* kernelContext_18)
{
    uint _S39 = body_of_0(k_0, kernelContext_18);
    thread float3 origin_1;
    structure_pose_0(_S39, 7U * _S39, q_6, &origin_1, kernelContext_18);
    float3 _S40 = (float4(*(kernelContext_18->geometry_0+3U * k_0)) ).xyz;
    thread Quat_0 _S41 = *q_6;
    float3 _S42 = rotate_0(&_S41, _S40);
    return origin_1 + _S42;
}

float float_bits_0(uint bits_0)
{
    return (as_type<float>((bits_0)));
}

float2 il_interval_0(uint k_1, float3 p_0, float3 d_1, float pad_0, KernelContext_0 thread* kernelContext_19)
{
    thread Quat_0 q_7;
    float3 _S43 = chunk_box_world_0(k_1, &q_7, kernelContext_19);
    uint _S44 = 3U * k_1;
    Quat_0 _S45 = quat_of_0(float4(*(kernelContext_19->geometry_0+(_S44 + 2U))) );
    thread Quat_0 _S46 = q_7;
    thread Quat_0 _S47 = _S45;
    Quat_0 _S48 = quat_mul_0(&_S46, &_S47);
    thread Quat_0 _S49 = _S48;
    Quat_0 _S50 = normalized_0(&_S49);
    float3 _S51 = (float4(*(kernelContext_19->geometry_0+(_S44 + 1U))) ).xyz;
    float inf_0 = float_bits_0(2139095040U);
    float t0_0 = - inf_0;
    float t1_0 = inf_0;
    uint ax_0 = 0U;
    for(;;)
    {
        if(ax_0 < 3U)
        {
        }
        else
        {
            break;
        }
        thread float3 e_0 = float3(0.0f) ;
        e_0[ax_0] = 1.0f;
        thread Quat_0 _S52 = _S50;
        float3 _S53 = rotate_0(&_S52, e_0);
        float o_1 = dot(p_0 - _S43, _S53);
        float dv_0 = dot(d_1, _S53);
        float ext_1 = _S51[ax_0] + pad_0;
        if((abs(dv_0)) < 9.99999971718068537e-10f)
        {
            if((abs(o_1)) > ext_1)
            {
                return float2(1.0f, 0.0f);
            }
            ax_0 = ax_0 + 1U;
            continue;
        }
        float ta_0 = (- ext_1 - o_1) / dv_0;
        float tb_0 = (ext_1 - o_1) / dv_0;
        float _S54 = min(t1_0, max(ta_0, tb_0));
        t0_0 = max(t0_0, min(ta_0, tb_0));
        t1_0 = _S54;
        ax_0 = ax_0 + 1U;
    }
    return float2(t0_0, t1_0);
}

uint a_il_0(uint b_9, KernelContext_0 thread* kernelContext_20)
{
    uint _S55 = a_strike_0(kernelContext_20);
    return _S55 + 23U * kernelContext_20->params_0->body_count_0 + 6U * b_9;
}

bool il_tube_0(uint k_2, uint thread* b_10, float2 thread* t_1, KernelContext_0 thread* kernelContext_21)
{
    *b_10 = 0U;
    *t_1 = float2(1.0f, 0.0f);
    if(k_2 >= (kernelContext_21->params_0->chunk_count_0))
    {
        return false;
    }
    uint _S56 = body_of_0(k_2, kernelContext_21);
    *b_10 = _S56;
    bool _S57 = il_struck_0(_S56, kernelContext_21);
    if(!_S57)
    {
        return false;
    }
    thread float3 contact_1;
    thread float3 d_2;
    thread float speed_1;
    il_path_0(*b_10, &contact_1, &d_2, &speed_1, kernelContext_21);
    IlStriker_0 _S58 = il_striker_0(*b_10, kernelContext_21);
    float2 _S59 = il_interval_0(k_2, contact_1, d_2, _S58.radius_0, kernelContext_21);
    *t_1 = _S59;
    bool _S60;
    if((_S59.x) <= (_S59.y))
    {
        float _S61 = (*t_1).y;
        uint _S62 = a_il_0(*b_10, kernelContext_21);
        uint _S63 = atomic_load_explicit(kernelContext_21->atom_0+_S62, memory_order_relaxed);
        _S60 = _S61 > (as_type<float>((_S63)));
    }
    else
    {
        _S60 = false;
    }
    return _S60;
}

uint strike_at_0(uint b_11, KernelContext_0 thread* kernelContext_22)
{
    return 2U * kernelContext_22->params_0->body_count_0 + 9U * kernelContext_22->params_0->chunk_count_0 + 3U * b_11;
}

bool struck_0(uint b_12, uint thread* shot_1, KernelContext_0 thread* kernelContext_23)
{
    uint _S64 = strike_at_0(b_12, kernelContext_23);
    uint k_3 = uint((float4(*(kernelContext_23->frames_0+_S64)) ).w);
    *shot_1 = k_3 - 1U;
    return k_3 != 0U;
}

bool il_struck_1(uint b_13, KernelContext_0 thread* kernelContext_24)
{
    thread uint shot_2;
    bool _S65;
    if((kernelContext_24->params_0->shot_count_0) > 0U)
    {
        _S65 = b_13 < (kernelContext_24->params_0->body_count_0);
    }
    else
    {
        _S65 = false;
    }
    if(_S65)
    {
        bool _S66 = struck_0(b_13, &shot_2, kernelContext_24);
        _S65 = _S66;
    }
    else
    {
        _S65 = false;
    }
    return _S65;
}

void il_path_1(uint b_14, float3 thread* contact_2, float3 thread* d_3, float thread* speed_2, KernelContext_0 thread* kernelContext_25)
{
    uint _S67 = strike_at_0(b_14, kernelContext_25);
    float3 rel_0 = (float4(*(kernelContext_25->frames_0+(_S67 + 1U))) ).xyz;
    float _S68 = length(rel_0);
    *speed_2 = _S68;
    *d_3 = rel_0 / float3(max(_S68, 9.999999960041972e-13f)) ;
    *contact_2 = (float4(*(kernelContext_25->frames_0+(_S67 + 2U))) ).xyz;
    return;
}

IlStriker_0 il_striker_1(uint b_15, KernelContext_0 thread* kernelContext_26)
{
    uint _S69 = strike_at_0(b_15, kernelContext_26);
    uint _S70 = 5U * (uint((float4(*(kernelContext_26->frames_0+_S69)) ).w) - 1U);
    float4 _S71 = float4(*(kernelContext_26->shots_0+_S70)) ;
    thread IlStriker_0 s_1;
    (&s_1)->body_0 = (as_type<uint>((_S71.x)));
    (&s_1)->bound_0 = _S71.y;
    (&s_1)->radius_0 = _S71.z;
    (&s_1)->mass_0 = _S71.w;
    float inv_mass_0 = (float4(*(kernelContext_26->bodies_0+7U * b_15)) ).w;
    float _S72;
    if(inv_mass_0 == 0.0f)
    {
        _S72 = (&s_1)->mass_0;
    }
    else
    {
        _S72 = (&s_1)->mass_0 / (1.0f + (&s_1)->mass_0 * inv_mass_0);
    }
    (&s_1)->m_eff_0 = _S72;
    uint _S73 = _S70 + 1U;
    (&s_1)->modulus_0 = (float4(*(kernelContext_26->shots_0+_S73)) ).x;
    (&s_1)->launch_0 = (as_type<uint>(((float4(*(kernelContext_26->shots_0+_S73)) ).y)));
    return s_1;
}

bool il_tube_1(uint k_4, uint thread* b_16, float2 thread* t_2, KernelContext_0 thread* kernelContext_27)
{
    *b_16 = 0U;
    *t_2 = float2(1.0f, 0.0f);
    if(k_4 >= (kernelContext_27->params_0->chunk_count_0))
    {
        return false;
    }
    uint _S74 = body_of_0(k_4, kernelContext_27);
    *b_16 = _S74;
    bool _S75 = il_struck_1(_S74, kernelContext_27);
    if(!_S75)
    {
        return false;
    }
    thread float3 contact_3;
    thread float3 d_4;
    thread float speed_3;
    il_path_1(*b_16, &contact_3, &d_4, &speed_3, kernelContext_27);
    IlStriker_0 _S76 = il_striker_1(*b_16, kernelContext_27);
    float2 _S77 = il_interval_0(k_4, contact_3, d_4, _S76.radius_0, kernelContext_27);
    *t_2 = _S77;
    bool _S78;
    if((_S77.x) <= (_S77.y))
    {
        float _S79 = (*t_2).y;
        uint _S80 = a_il_0(*b_16, kernelContext_27);
        uint _S81 = atomic_load_explicit(kernelContext_27->atom_0+_S80, memory_order_relaxed);
        _S78 = _S79 > (as_type<float>((_S81)));
    }
    else
    {
        _S78 = false;
    }
    return _S78;
}

uint il_entry_0(uint b_17, KernelContext_0 thread* kernelContext_28)
{
    uint _S82 = a_cs_0(b_17, kernelContext_28);
    uint _S83 = atomic_load_explicit(kernelContext_28->atom_0+(_S82 + 1U), memory_order_relaxed);
    return _S83 - 1U;
}

uint il_entry_1(uint b_18, KernelContext_0 thread* kernelContext_29)
{
    uint _S84 = a_strike_0(kernelContext_29);
    uint _S85 = atomic_load_explicit(kernelContext_29->atom_0+(_S84 + 9U * b_18 + 8U), memory_order_relaxed);
    return _S85;
}

uint w_alive_0(KernelContext_0 thread* kernelContext_30)
{
    return kernelContext_30->params_0->chunk_count_0;
}

uint w_label_0(KernelContext_0 thread* kernelContext_31)
{
    uint _S86 = w_alive_0(kernelContext_31);
    return _S86 + kernelContext_31->params_0->bond_count_0;
}

uint w_slot_0(KernelContext_0 thread* kernelContext_32)
{
    uint _S87 = w_label_0(kernelContext_32);
    return _S87 + kernelContext_32->params_0->chunk_count_0;
}

uint w_new_0(KernelContext_0 thread* kernelContext_33)
{
    uint _S88 = w_slot_0(kernelContext_33);
    return _S88 + kernelContext_33->params_0->chunk_count_0;
}

uint w_rank_0(KernelContext_0 thread* kernelContext_34)
{
    uint _S89 = w_new_0(kernelContext_34);
    return _S89 + kernelContext_34->params_0->chunk_count_0;
}

uint w_free_0(KernelContext_0 thread* kernelContext_35)
{
    uint _S90 = w_rank_0(kernelContext_35);
    return _S90 + kernelContext_35->params_0->chunk_count_0;
}

uint w_free_rank_0(KernelContext_0 thread* kernelContext_36)
{
    uint _S91 = w_free_0(kernelContext_36);
    return _S91 + kernelContext_36->params_0->body_count_0;
}

uint w_free_list_0(KernelContext_0 thread* kernelContext_37)
{
    uint _S92 = w_free_rank_0(kernelContext_37);
    return _S92 + kernelContext_37->params_0->body_count_0;
}

uint w_pulses_0(KernelContext_0 thread* kernelContext_38)
{
    uint _S93 = w_free_list_0(kernelContext_38);
    return _S93 + kernelContext_38->params_0->body_count_0 + 2050U;
}

uint w_marks_0(KernelContext_0 thread* kernelContext_39)
{
    uint _S94 = w_pulses_0(kernelContext_39);
    return _S94 + 4U * kernelContext_39->params_0->chunk_count_0;
}

uint w_carry_0(KernelContext_0 thread* kernelContext_40)
{
    uint _S95 = w_marks_0(kernelContext_40);
    return _S95 + kernelContext_40->params_0->chunk_count_0;
}

uint w_il_tube_0(KernelContext_0 thread* kernelContext_41)
{
    uint _S96 = w_carry_0(kernelContext_41);
    return _S96 + 2U * kernelContext_41->params_0->chunk_count_0 + kernelContext_41->params_0->body_count_0;
}

uint w_host_breaks_0(KernelContext_0 thread* kernelContext_42)
{
    uint _S97 = w_il_tube_0(kernelContext_42);
    return _S97 + 2U * kernelContext_42->params_0->chunk_count_0;
}

uint w_cs_rows_0(KernelContext_0 thread* kernelContext_43)
{
    uint _S98 = w_host_breaks_0(kernelContext_43);
    return _S98 + 1U + kernelContext_43->params_0->bond_count_0;
}

uint cs_rows_0(KernelContext_0 thread* kernelContext_44)
{
    uint _S99 = w_cs_rows_0(kernelContext_44);
    return min(*(kernelContext_44->work_0+_S99), kernelContext_44->params_0->cs_row_cap_0);
}

uint cs_row_0(uint r_3, KernelContext_0 thread* kernelContext_45)
{
    return 8U * (kernelContext_45->params_0->cs_row_offset_0 + r_3);
}

float cs_angular_0(uint b_19, float3 r_4, float3 u_0, KernelContext_0 thread* kernelContext_46)
{
    uint at_0 = 7U * b_19;
    thread Quat_0 _S100 = quat_of_0(float4(*(kernelContext_46->bodies_0+(at_0 + 1U))) );
    Quat_0 _S101 = conj_0(&_S100);
    float3 _S102 = cross(r_4, u_0);
    thread Quat_0 _S103 = _S101;
    float3 _S104 = rotate_0(&_S103, _S102);
    return dot(_S104 * (float4(*(kernelContext_46->bodies_0+(at_0 + 2U))) ).xyz, _S104);
}

bool cs_side_0(uint r_5, uint side_0, uint thread* k_5, uint thread* s_2, uint thread* ob_0, uint thread* co_0, float3 thread* p_1, float3 thread* u_1, float thread* v_2, float thread* m_eff_1, float thread* t_in_0, KernelContext_0 thread* kernelContext_47)
{
    *t_in_0 = 0.0f;
    *k_5 = 4294967295U;
    *s_2 = 4294967295U;
    *ob_0 = 4294967295U;
    *co_0 = 4294967295U;
    float3 _S105 = float3(0.0f) ;
    *p_1 = _S105;
    *u_1 = _S105;
    *v_2 = 0.0f;
    *m_eff_1 = 0.0f;
    uint _S106 = cs_row_0(r_5, kernelContext_47);
    uint4 ids_1 = (as_type<uint4>((float4(*(kernelContext_47->engine_contacts_0+_S106)) )));
    if((ids_1.w) == 0U)
    {
        return false;
    }
    bool _S107 = side_0 == 0U;
    uint cm_0;
    if(_S107)
    {
        cm_0 = ids_1.x;
    }
    else
    {
        cm_0 = ids_1.y;
    }
    uint _S108;
    if(_S107)
    {
        _S108 = ids_1.y;
    }
    else
    {
        _S108 = ids_1.x;
    }
    *co_0 = _S108;
    uint _S109 = (uint4(*(kernelContext_47->collider_info_0+2U * cm_0)) ).x;
    *k_5 = _S109;
    bool _S110;
    if(_S109 == 4294967295U)
    {
        _S110 = true;
    }
    else
    {
        _S110 = (*k_5) >= (kernelContext_47->params_0->chunk_count_0);
    }
    if(_S110)
    {
        _S110 = true;
    }
    else
    {
        _S110 = ((uint4(*(kernelContext_47->collider_info_0+2U * *co_0)) ).z) != 2U;
    }
    if(_S110)
    {
        return false;
    }
    uint _S111 = body_of_0(*k_5, kernelContext_47);
    *s_2 = _S111;
    uint _S112 = (as_type<uint>(((float4(*(kernelContext_47->colliders_0+4U * *co_0)) ).x)));
    *ob_0 = _S112;
    if(_S112 == (*s_2))
    {
        _S110 = true;
    }
    else
    {
        _S110 = (*ob_0) >= (kernelContext_47->params_0->max_bodies_0);
    }
    if(_S110)
    {
        return false;
    }
    uint launch_1 = (uint4(*(kernelContext_47->collider_info_0+(2U * *co_0 + 1U))) ).w;
    if(launch_1 != 0U)
    {
        uint _S113 = w_marks_0(kernelContext_47);
        _S110 = (*(kernelContext_47->work_0+(_S113 + *k_5))) == launch_1;
    }
    else
    {
        _S110 = false;
    }
    if(_S110)
    {
        return false;
    }
    uint bs_0 = 7U * *s_2;
    uint bo_0 = 7U * *ob_0;
    float inv_o_0 = (float4(*(kernelContext_47->bodies_0+bo_0)) ).w;
    if(!(inv_o_0 > 0.0f))
    {
        return false;
    }
    float3 n_2 = (float4(*(kernelContext_47->engine_contacts_0+(_S106 + 1U))) ).xyz;
    float3 _S114;
    if(_S107)
    {
        _S114 = - n_2;
    }
    else
    {
        _S114 = n_2;
    }
    *u_1 = _S114;
    Quat_0 _S115 = quat_of_0(float4(*(kernelContext_47->bodies_0+(bs_0 + 1U))) );
    if(_S107)
    {
        _S114 = (float4(*(kernelContext_47->engine_contacts_0+(_S106 + 2U))) ).xyz;
    }
    else
    {
        _S114 = (float4(*(kernelContext_47->engine_contacts_0+(_S106 + 3U))) ).xyz;
    }
    thread Quat_0 _S116 = _S115;
    float3 _S117 = rotate_0(&_S116, _S114);
    Quat_0 _S118 = quat_of_0(float4(*(kernelContext_47->bodies_0+(bo_0 + 1U))) );
    if(_S107)
    {
        _S114 = (float4(*(kernelContext_47->engine_contacts_0+(_S106 + 3U))) ).xyz;
    }
    else
    {
        _S114 = (float4(*(kernelContext_47->engine_contacts_0+(_S106 + 2U))) ).xyz;
    }
    thread Quat_0 _S119 = _S118;
    float3 _S120 = rotate_0(&_S119, _S114);
    float3 _S121 = (float4(*(kernelContext_47->bodies_0+bs_0)) ).xyz + _S117;
    *p_1 = _S121;
    float gap_0 = dot(_S121 - ((float4(*(kernelContext_47->bodies_0+bo_0)) ).xyz + _S120), *u_1);
    float _S122 = dot((float4(*(kernelContext_47->bodies_0+(bo_0 + 3U))) ).xyz + cross((float4(*(kernelContext_47->bodies_0+(bo_0 + 4U))) ).xyz, _S120) - ((float4(*(kernelContext_47->bodies_0+(bs_0 + 3U))) ).xyz + cross((float4(*(kernelContext_47->bodies_0+(bs_0 + 4U))) ).xyz, _S117)), *u_1);
    *v_2 = _S122;
    if(!(_S122 > (kernelContext_47->params_0->strike_speed_0)))
    {
        return false;
    }
    float _S123 = (float4(*(kernelContext_47->bodies_0+bs_0)) ).w;
    float _S124 = cs_angular_0(*s_2, _S117, *u_1, kernelContext_47);
    float _S125 = _S123 + _S124 + inv_o_0;
    float _S126 = cs_angular_0(*ob_0, _S120, *u_1, kernelContext_47);
    float w_1 = _S125 + _S126;
    if(!(w_1 > 0.0f))
    {
        return false;
    }
    *m_eff_1 = 1.0f / w_1;
    *t_in_0 = clamp(gap_0 / *v_2, 0.0f, kernelContext_47->params_0->dt_0);
    return true;
}

uint3 cs_identity_0(uint r_6, uint side_1, KernelContext_0 thread* kernelContext_48)
{
    uint _S127 = cs_row_0(r_6, kernelContext_48);
    uint4 ids_2 = (as_type<uint4>((float4(*(kernelContext_48->engine_contacts_0+_S127)) )));
    uint3 _S128;
    if(side_1 == 0U)
    {
        _S128 = uint3(ids_2.x, ids_2.y, 2U * ids_2.z);
    }
    else
    {
        _S128 = uint3(ids_2.y, ids_2.x, 2U * ids_2.z + 1U);
    }
    return _S128;
}

void cs_pick_0(uint r_7, KernelContext_0 thread* kernelContext_49)
{
    uint _S129 = cs_rows_0(kernelContext_49);
    if(r_7 >= _S129)
    {
        return;
    }
    uint side_2 = 0U;
    for(;;)
    {
        if(side_2 < 2U)
        {
        }
        else
        {
            break;
        }
        thread uint k_6;
        thread uint s_3;
        thread uint ob_1;
        thread uint co_1;
        thread float3 p_2;
        thread float3 u_2;
        thread float v_3;
        thread float m_eff_2;
        thread float t_in_1;
        bool _S130 = cs_side_0(r_7, side_2, &k_6, &s_3, &ob_1, &co_1, &p_2, &u_2, &v_3, &m_eff_2, &t_in_1, kernelContext_49);
        bool _S131;
        if(!_S130)
        {
            _S131 = true;
        }
        else
        {
            uint _S132 = (as_type<uint>((m_eff_2 * v_3)));
            uint _S133 = a_cs_0(s_3, kernelContext_49);
            uint _S134 = atomic_load_explicit(kernelContext_49->atom_0+_S133, memory_order_relaxed);
            _S131 = _S132 != _S134;
        }
        if(_S131)
        {
            side_2 = side_2 + 1U;
            continue;
        }
        uint3 _S135 = cs_identity_0(r_7, side_2, kernelContext_49);
        uint _S136 = a_cs_0(s_3, kernelContext_49);
        uint _S137 = atomic_load_explicit(kernelContext_49->atom_0+(_S136 + 2U), memory_order_relaxed);
        if((~_S137) != (_S135.x))
        {
            side_2 = side_2 + 1U;
            continue;
        }
        uint _S138 = atomic_load_explicit(kernelContext_49->atom_0+(_S136 + 9U), memory_order_relaxed);
        if((~_S138) != (_S135.y))
        {
            side_2 = side_2 + 1U;
            continue;
        }
        uint _S139 = atomic_load_explicit(kernelContext_49->atom_0+(_S136 + 10U), memory_order_relaxed);
        if((~_S139) != (_S135.z))
        {
            side_2 = side_2 + 1U;
            continue;
        }
        atomic_store_explicit(kernelContext_49->atom_0+(_S136 + 11U), 2U * r_7 + side_2 + 1U, memory_order_relaxed);
        side_2 = side_2 + 1U;
    }
    return;
}

void cs_pick_1(uint r_8, KernelContext_0 thread* kernelContext_50)
{
    uint _S140 = cs_rows_0(kernelContext_50);
    if(r_8 >= _S140)
    {
        return;
    }
    uint side_3 = 0U;
    for(;;)
    {
        if(side_3 < 2U)
        {
        }
        else
        {
            break;
        }
        thread uint k_7;
        thread uint s_4;
        thread uint ob_2;
        thread uint co_2;
        thread float3 p_3;
        thread float3 u_3;
        thread float v_4;
        thread float m_eff_3;
        thread float t_in_2;
        bool _S141 = cs_side_0(r_8, side_3, &k_7, &s_4, &ob_2, &co_2, &p_3, &u_3, &v_4, &m_eff_3, &t_in_2, kernelContext_50);
        bool _S142;
        if(!_S141)
        {
            _S142 = true;
        }
        else
        {
            uint _S143 = (as_type<uint>((m_eff_3 * v_4)));
            uint _S144 = a_cs_0(s_4, kernelContext_50);
            uint _S145 = atomic_load_explicit(kernelContext_50->atom_0+_S144, memory_order_relaxed);
            _S142 = _S143 != _S145;
        }
        if(_S142)
        {
            side_3 = side_3 + 1U;
            continue;
        }
        uint3 _S146 = cs_identity_0(r_8, side_3, kernelContext_50);
        uint _S147 = a_cs_0(s_4, kernelContext_50);
        uint _S148 = atomic_load_explicit(kernelContext_50->atom_0+(_S147 + 2U), memory_order_relaxed);
        if((~_S148) != (_S146.x))
        {
            side_3 = side_3 + 1U;
            continue;
        }
        uint _S149 = atomic_load_explicit(kernelContext_50->atom_0+(_S147 + 9U), memory_order_relaxed);
        if((~_S149) != (_S146.y))
        {
            side_3 = side_3 + 1U;
            continue;
        }
        uint _S150 = atomic_fetch_max_explicit(kernelContext_50->atom_0+(_S147 + 10U), ~_S146.z, memory_order_relaxed);
        side_3 = side_3 + 1U;
    }
    return;
}

void cs_pick_2(uint r_9, KernelContext_0 thread* kernelContext_51)
{
    uint _S151 = cs_rows_0(kernelContext_51);
    if(r_9 >= _S151)
    {
        return;
    }
    uint side_4 = 0U;
    for(;;)
    {
        if(side_4 < 2U)
        {
        }
        else
        {
            break;
        }
        thread uint k_8;
        thread uint s_5;
        thread uint ob_3;
        thread uint co_3;
        thread float3 p_4;
        thread float3 u_4;
        thread float v_5;
        thread float m_eff_4;
        thread float t_in_3;
        bool _S152 = cs_side_0(r_9, side_4, &k_8, &s_5, &ob_3, &co_3, &p_4, &u_4, &v_5, &m_eff_4, &t_in_3, kernelContext_51);
        bool _S153;
        if(!_S152)
        {
            _S153 = true;
        }
        else
        {
            uint _S154 = (as_type<uint>((m_eff_4 * v_5)));
            uint _S155 = a_cs_0(s_5, kernelContext_51);
            uint _S156 = atomic_load_explicit(kernelContext_51->atom_0+_S155, memory_order_relaxed);
            _S153 = _S154 != _S156;
        }
        if(_S153)
        {
            side_4 = side_4 + 1U;
            continue;
        }
        uint3 _S157 = cs_identity_0(r_9, side_4, kernelContext_51);
        uint _S158 = a_cs_0(s_5, kernelContext_51);
        uint _S159 = atomic_load_explicit(kernelContext_51->atom_0+(_S158 + 2U), memory_order_relaxed);
        if((~_S159) != (_S157.x))
        {
            side_4 = side_4 + 1U;
            continue;
        }
        uint _S160 = atomic_fetch_max_explicit(kernelContext_51->atom_0+(_S158 + 9U), ~_S157.y, memory_order_relaxed);
        side_4 = side_4 + 1U;
    }
    return;
}

void cs_pick_3(uint r_10, KernelContext_0 thread* kernelContext_52)
{
    uint _S161 = cs_rows_0(kernelContext_52);
    if(r_10 >= _S161)
    {
        return;
    }
    uint side_5 = 0U;
    for(;;)
    {
        if(side_5 < 2U)
        {
        }
        else
        {
            break;
        }
        thread uint k_9;
        thread uint s_6;
        thread uint ob_4;
        thread uint co_4;
        thread float3 p_5;
        thread float3 u_5;
        thread float v_6;
        thread float m_eff_5;
        thread float t_in_4;
        bool _S162 = cs_side_0(r_10, side_5, &k_9, &s_6, &ob_4, &co_4, &p_5, &u_5, &v_6, &m_eff_5, &t_in_4, kernelContext_52);
        bool _S163;
        if(!_S162)
        {
            _S163 = true;
        }
        else
        {
            uint _S164 = (as_type<uint>((m_eff_5 * v_6)));
            uint _S165 = a_cs_0(s_6, kernelContext_52);
            uint _S166 = atomic_load_explicit(kernelContext_52->atom_0+_S165, memory_order_relaxed);
            _S163 = _S164 != _S166;
        }
        if(_S163)
        {
            side_5 = side_5 + 1U;
            continue;
        }
        uint3 _S167 = cs_identity_0(r_10, side_5, kernelContext_52);
        uint _S168 = a_cs_0(s_6, kernelContext_52);
        uint _S169 = atomic_fetch_max_explicit(kernelContext_52->atom_0+(_S168 + 2U), ~_S167.x, memory_order_relaxed);
        side_5 = side_5 + 1U;
    }
    return;
}

struct IlPlace_0
{
    float along_0;
    float radial_0;
    bool entry_0;
    bool crossed_0;
};

bool il_crossed_0(uint k_10, float3 a_1, float3 d_5, float length_0, float r_11, KernelContext_0 thread* kernelContext_53)
{
    thread Quat_0 q_8;
    float3 _S170 = chunk_box_world_0(k_10, &q_8, kernelContext_53);
    uint _S171 = 3U * k_10;
    Quat_0 _S172 = quat_of_0(float4(*(kernelContext_53->geometry_0+(_S171 + 2U))) );
    thread Quat_0 _S173 = q_8;
    thread Quat_0 _S174 = _S172;
    Quat_0 _S175 = quat_mul_0(&_S173, &_S174);
    thread Quat_0 _S176 = _S175;
    Quat_0 _S177 = normalized_0(&_S176);
    float3 half_0 = (float4(*(kernelContext_53->geometry_0+(_S171 + 1U))) ).xyz;
    thread Quat_0 _S178 = _S177;
    Quat_0 _S179 = conj_0(&_S178);
    float3 _S180 = a_1 - _S170;
    thread Quat_0 _S181 = _S179;
    float3 _S182 = rotate_0(&_S181, _S180);
    thread Quat_0 _S183 = _S179;
    float3 _S184 = rotate_0(&_S183, d_5);
    float lo_0 = 0.0f;
    float hi_0 = length_0;
    uint pass_0 = 0U;
    for(;;)
    {
        if(pass_0 < 40U)
        {
        }
        else
        {
            break;
        }
        float _S185 = hi_0 - lo_0;
        float m1_0 = lo_0 + _S185 / 3.0f;
        float m2_0 = hi_0 - _S185 / 3.0f;
        float3 _S186 = float3(0.0f) ;
        float3 e1_0 = max(abs(_S182 + _S184 * float3(m1_0) ) - half_0, _S186);
        float3 e2_0 = max(abs(_S182 + _S184 * float3(m2_0) ) - half_0, _S186);
        if((dot(e1_0, e1_0)) <= (dot(e2_0, e2_0)))
        {
            hi_0 = m2_0;
        }
        else
        {
            lo_0 = m1_0;
        }
        pass_0 = pass_0 + 1U;
    }
    float3 e_1 = max(abs(_S182 + _S184 * float3((0.5f * (lo_0 + hi_0))) ) - half_0, float3(0.0f) );
    return (dot(e_1, e_1)) < (0.99980002641677856f * r_11 * r_11);
}

IlPlace_0 il_place_0(uint k_11, uint entry_1, float3 contact_4, float3 d_6, float r_12, float h_0, KernelContext_0 thread* kernelContext_54)
{
    uint _S187 = body_of_0(k_11, kernelContext_54);
    thread Quat_0 q_9;
    thread float3 origin_2;
    structure_pose_0(_S187, 7U * _S187, &q_9, &origin_2, kernelContext_54);
    float3 _S188 = (float4(*(kernelContext_54->chunks_0+4U * k_11)) ).xyz;
    thread Quat_0 _S189 = q_9;
    float3 _S190 = rotate_0(&_S189, _S188);
    float3 rel_1 = origin_2 + _S190 - contact_4;
    thread IlPlace_0 p_6;
    float _S191 = dot(rel_1, d_6);
    (&p_6)->along_0 = _S191;
    (&p_6)->radial_0 = length(rel_1 - d_6 * float3(_S191) );
    (&p_6)->entry_0 = k_11 == entry_1;
    bool _S192 = il_crossed_0(k_11, contact_4 - d_6 * float3(r_12) , d_6, h_0 + 2.0f * r_12, r_12, kernelContext_54);
    (&p_6)->crossed_0 = _S192;
    return p_6;
}

bool il_plug_0(uint outcome_0, float r_13, float h_1, const IlPlace_0 thread* p_7)
{
    bool _S193;
    if((outcome_0 & 8U) != 0U)
    {
        if(p_7->entry_0)
        {
            _S193 = true;
        }
        else
        {
            _S193 = p_7->crossed_0;
        }
        if(_S193)
        {
            _S193 = true;
        }
        else
        {
            float _S194 = p_7->along_0;
            if((p_7->along_0) >= 0.0f)
            {
                _S193 = _S194 <= h_1;
            }
            else
            {
                _S193 = false;
            }
            if(_S193)
            {
                _S193 = (p_7->radial_0) <= (r_13 + _S194);
            }
            else
            {
                _S193 = false;
            }
        }
    }
    else
    {
        _S193 = false;
    }
    return _S193;
}

bool il_scab_0(uint outcome_1, float r_14, float h_2, float scab_0, const IlPlace_0 thread* p_8)
{
    bool _S195;
    if((outcome_1 & 4U) != 0U)
    {
        _S195 = (p_8->along_0) >= (h_2 - scab_0);
    }
    else
    {
        _S195 = false;
    }
    if(_S195)
    {
        _S195 = (p_8->along_0) <= h_2;
    }
    else
    {
        _S195 = false;
    }
    if(_S195)
    {
        _S195 = (p_8->radial_0) <= (r_14 + h_2);
    }
    else
    {
        _S195 = false;
    }
    return _S195;
}

bool il_crater_0(uint outcome_2, float r_15, float depth_0, float a_2, const IlPlace_0 thread* p_9)
{
    bool _S196;
    if((outcome_2 & 2U) != 0U)
    {
        _S196 = (p_9->along_0) >= 0.0f;
    }
    else
    {
        _S196 = false;
    }
    if(_S196)
    {
        _S196 = (p_9->along_0) <= depth_0;
    }
    else
    {
        _S196 = false;
    }
    if(_S196)
    {
        _S196 = (p_9->radial_0) <= (max(r_15, a_2));
    }
    else
    {
        _S196 = false;
    }
    return _S196;
}

uint a_counters_1(KernelContext_0 thread* kernelContext_55)
{
    uint _S197 = a_best_root_0(kernelContext_55);
    return _S197 + kernelContext_55->params_0->body_count_0;
}

uint a_strike_dist_0(KernelContext_0 thread* kernelContext_56)
{
    uint _S198 = a_cs_0(0U, kernelContext_56);
    return _S198 + 12U * kernelContext_56->params_0->body_count_0;
}

uint a_events_0(KernelContext_0 thread* kernelContext_57)
{
    uint _S199 = a_strike_dist_0(kernelContext_57);
    return _S199 + kernelContext_57->params_0->chunk_count_0;
}

void event_broken_0(uint bond_0, KernelContext_0 thread* kernelContext_58)
{
    if((kernelContext_58->params_0->ev_broken_cap_0) == 0U)
    {
        return;
    }
    uint _S200 = a_counters_1(kernelContext_58);
    uint i_0 = atomic_fetch_add_explicit(kernelContext_58->atom_0+(_S200 + 20U), 1U, memory_order_relaxed);
    if(i_0 < (kernelContext_58->params_0->ev_broken_cap_0))
    {
        uint _S201 = a_events_0(kernelContext_58);
        atomic_store_explicit(kernelContext_58->atom_0+(_S201 + i_0), bond_0, memory_order_relaxed);
    }
    else
    {
        uint _S202 = atomic_fetch_or_explicit(kernelContext_58->atom_0+(_S200 + 3U), 128U, memory_order_relaxed);
    }
    return;
}

void il_breaks_0(uint i_1, KernelContext_0 thread* kernelContext_59)
{
    bool cut_0;
    if(i_1 >= (kernelContext_59->params_0->bond_count_0))
    {
        cut_0 = true;
    }
    else
    {
        uint _S203 = w_alive_0(kernelContext_59);
        cut_0 = (*(kernelContext_59->work_0+(_S203 + i_1))) == 0U;
    }
    if(cut_0)
    {
        return;
    }
    uint4 _S204 = uint4(*(kernelContext_59->bonds_0+i_1)) ;
    uint _S205 = _S204.x;
    uint _S206 = body_of_0(_S205, kernelContext_59);
    bool _S207 = il_struck_0(_S206, kernelContext_59);
    if(!_S207)
    {
        return;
    }
    uint _S208 = lp_body_0(_S206, kernelContext_59);
    float4 _S209 = float4(*(kernelContext_59->lp_0+_S208)) ;
    float4 _S210 = float4(*(kernelContext_59->lp_0+(_S208 + 1U))) ;
    uint outcome_3 = (as_type<uint>((_S209.w)));
    if((outcome_3 & 14U) == 0U)
    {
        return;
    }
    thread float3 contact_5;
    thread float3 d_7;
    thread float speed_4;
    il_path_0(_S206, &contact_5, &d_7, &speed_4, kernelContext_59);
    uint _S211 = il_entry_0(_S206, kernelContext_59);
    IlStriker_0 _S212 = il_striker_0(_S206, kernelContext_59);
    float _S213 = max(_S212.radius_0, 0.00100000004749745f);
    float h_3 = _S209.x;
    IlPlace_0 _S214 = il_place_0(_S205, _S211, contact_5, d_7, _S213, h_3, kernelContext_59);
    IlPlace_0 _S215 = il_place_0(_S204.y, _S211, contact_5, d_7, _S213, h_3, kernelContext_59);
    thread IlPlace_0 _S216 = _S214;
    bool _S217 = il_plug_0(outcome_3, _S213, h_3, &_S216);
    thread IlPlace_0 _S218 = _S215;
    bool _S219 = il_plug_0(outcome_3, _S213, h_3, &_S218);
    if(_S217 != _S219)
    {
        cut_0 = true;
    }
    else
    {
        float _S220 = _S210.y;
        thread IlPlace_0 _S221 = _S214;
        bool _S222 = il_scab_0(outcome_3, _S213, h_3, _S220, &_S221);
        thread IlPlace_0 _S223 = _S215;
        bool _S224 = il_scab_0(outcome_3, _S213, h_3, _S220, &_S223);
        cut_0 = _S222 != _S224;
    }
    if(cut_0)
    {
        cut_0 = true;
    }
    else
    {
        float _S225 = _S210.x;
        float _S226 = _S210.z;
        thread IlPlace_0 _S227 = _S214;
        bool _S228 = il_crater_0(outcome_3, _S213, _S225, _S226, &_S227);
        cut_0 = _S228;
    }
    if(cut_0)
    {
        cut_0 = true;
    }
    else
    {
        float _S229 = _S210.x;
        float _S230 = _S210.z;
        thread IlPlace_0 _S231 = _S215;
        bool _S232 = il_crater_0(outcome_3, _S213, _S229, _S230, &_S231);
        cut_0 = _S232;
    }
    if(cut_0)
    {
        uint _S233 = w_alive_0(kernelContext_59);
        *(kernelContext_59->work_0+(_S233 + i_1)) = 0U;
        uint _S234 = a_dirty_0(kernelContext_59);
        uint _S235 = atomic_fetch_or_explicit(kernelContext_59->atom_0+(_S234 + _S206), 1U, memory_order_relaxed);
        uint _S236 = a_counters_1(kernelContext_59);
        uint _S237 = atomic_fetch_add_explicit(kernelContext_59->atom_0+_S236, 1U, memory_order_relaxed);
        uint _S238 = atomic_fetch_add_explicit(kernelContext_59->atom_0+(_S236 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_1, kernelContext_59);
        uint _S239 = atomic_fetch_add_explicit(kernelContext_59->atom_0+(_S236 + 17U), 1U, memory_order_relaxed);
    }
    return;
}

float3 to_rubble_0(float3 v_7)
{
    return float3(v_7.x, v_7.z, - v_7.y);
}

float read64_0(uint at_1, float scale_0, KernelContext_0 thread* kernelContext_60)
{
    uint _S240 = atomic_load_explicit(kernelContext_60->atom_0+(at_1 + 1U), memory_order_relaxed);
    int hi_1 = (as_type<int>((_S240)));
    uint lo_1 = atomic_load_explicit(kernelContext_60->atom_0+at_1, memory_order_relaxed);
    return (float(hi_1) * 4.294967296e+09f + float(lo_1)) / scale_0;
}

void il_carry_0(uint k_12, KernelContext_0 thread* kernelContext_61)
{
    if(k_12 >= (kernelContext_61->params_0->chunk_count_0))
    {
        return;
    }
    uint _S241 = w_carry_0(kernelContext_61);
    uint _S242 = _S241 + k_12;
    uint device* _S243 = kernelContext_61->work_0+_S242;
    uint c_2 = *_S243;
    if((*_S243) == 0U)
    {
        return;
    }
    *(kernelContext_61->work_0+_S242) = 0U;
    uint b0_0 = c_2 - 1U;
    bool _S244 = il_struck_0(b0_0, kernelContext_61);
    if(!_S244)
    {
        return;
    }
    thread float3 contact_6;
    thread float3 d_8;
    thread float speed_5;
    il_path_0(b0_0, &contact_6, &d_8, &speed_5, kernelContext_61);
    float3 dr_0 = to_rubble_0(d_8);
    IlStriker_0 _S245 = il_striker_0(b0_0, kernelContext_61);
    uint _S246 = a_il_0(b0_0, kernelContext_61);
    float _S247 = read64_0(_S246 + 2U, kernelContext_61->params_0->scale_m_0, kernelContext_61);
    float3 v_wall_0 = (float4(*(kernelContext_61->bodies_0+(7U * b0_0 + 3U))) ).xyz;
    uint _S248 = 7U * _S245.body_0;
    float3 v_shot_0 = (float4(*(kernelContext_61->bodies_0+(_S248 + 3U))) ).xyz;
    float closing_0 = dot(v_shot_0 - v_wall_0, dr_0);
    float v_r_0 = _S245.mass_0 * closing_0 / (_S245.mass_0 + _S247);
    float3 _S249 = v_shot_0 + dr_0 * float3((v_r_0 - closing_0)) ;
    float3 _S250 = v_wall_0 + dr_0 * float3(v_r_0) ;
    float _S251 = il_t_in_0(b0_0, kernelContext_61);
    float3 _S252 = (float4(*(kernelContext_61->bodies_0+_S248)) ).xyz + dr_0 * float3(((speed_5 - v_r_0) * clamp(_S251, 0.0f, kernelContext_61->params_0->dt_0))) ;
    uint _S253 = body_of_0(k_12, kernelContext_61);
    uint region_0 = 0U;
    for(;;)
    {
        if(region_0 < 2U)
        {
        }
        else
        {
            break;
        }
        uint s_at_0 = 7U * (_S245.body_0 + region_0 * kernelContext_61->params_0->max_bodies_0);
        (*(kernelContext_61->bodies_0+s_at_0)).xyz = _S252;
        (*(kernelContext_61->bodies_0+(s_at_0 + 3U))).xyz = _S249;
        (*(kernelContext_61->bodies_0+(7U * (_S253 + region_0 * kernelContext_61->params_0->max_bodies_0) + 3U))).xyz = _S250;
        region_0 = region_0 + 1U;
    }
    return;
}

void add64_0(uint at_2, float value_0, float scale_1, KernelContext_0 thread* kernelContext_62)
{
    float x_1 = round(value_0 * scale_1);
    float x_2;
    if(!((abs(x_1)) < 1.073741824e+09f))
    {
        uint _S254 = a_counters_1(kernelContext_62);
        uint _S255 = atomic_fetch_or_explicit(kernelContext_62->atom_0+(_S254 + 3U), 2U, memory_order_relaxed);
        x_2 = 0.0f;
    }
    else
    {
        x_2 = x_1;
    }
    int v_8 = int(x_2);
    uint lo_2 = (as_type<uint>((v_8)));
    uint old_0 = atomic_fetch_add_explicit(kernelContext_62->atom_0+at_2, lo_2, memory_order_relaxed);
    uint carry_0;
    if((old_0 + lo_2) < old_0)
    {
        carry_0 = 1U;
    }
    else
    {
        carry_0 = 0U;
    }
    uint _S256;
    if(v_8 < int(0))
    {
        _S256 = 4294967295U;
    }
    else
    {
        _S256 = 0U;
    }
    uint hi_2 = _S256 + carry_0;
    if(hi_2 != 0U)
    {
        uint _S257 = atomic_fetch_add_explicit(kernelContext_62->atom_0+(at_2 + 1U), hi_2, memory_order_relaxed);
    }
    return;
}

void il_mark_0(uint k_13, KernelContext_0 thread* kernelContext_63)
{
    if(k_13 >= (kernelContext_63->params_0->chunk_count_0))
    {
        return;
    }
    uint _S258 = body_of_0(k_13, kernelContext_63);
    bool _S259 = il_struck_0(_S258, kernelContext_63);
    if(!_S259)
    {
        return;
    }
    uint _S260 = lp_body_0(_S258, kernelContext_63);
    float4 _S261 = float4(*(kernelContext_63->lp_0+_S260)) ;
    float4 _S262 = float4(*(kernelContext_63->lp_0+(_S260 + 1U))) ;
    uint outcome_4 = (as_type<uint>((_S261.w)));
    if((outcome_4 & 14U) == 0U)
    {
        return;
    }
    thread float3 contact_7;
    thread float3 d_9;
    thread float speed_6;
    il_path_0(_S258, &contact_7, &d_9, &speed_6, kernelContext_63);
    uint _S263 = il_entry_0(_S258, kernelContext_63);
    IlStriker_0 _S264 = il_striker_0(_S258, kernelContext_63);
    float _S265 = max(_S264.radius_0, 0.00100000004749745f);
    float _S266 = _S261.x;
    IlPlace_0 _S267 = il_place_0(k_13, _S263, contact_7, d_9, _S265, _S266, kernelContext_63);
    thread IlPlace_0 _S268 = _S267;
    bool _S269 = il_plug_0(outcome_4, _S265, _S266, &_S268);
    if((_S264.launch_0) != 0U)
    {
        float2 _S270 = il_interval_0(k_13, contact_7 - d_9 * float3(_S264.bound_0) , d_9, _S264.bound_0, kernelContext_63);
        float _S271 = _S270.x;
        float _S272 = _S270.y;
        bool path_0;
        if(_S271 <= _S272)
        {
            path_0 = _S271 <= (_S266 + 2.0f * _S264.bound_0);
        }
        else
        {
            path_0 = false;
        }
        if(path_0)
        {
            path_0 = _S272 >= 0.0f;
        }
        else
        {
            path_0 = false;
        }
        if(_S269)
        {
            path_0 = true;
        }
        if(path_0)
        {
            path_0 = true;
        }
        else
        {
            float _S273 = _S262.y;
            thread IlPlace_0 _S274 = _S267;
            bool _S275 = il_scab_0(outcome_4, _S265, _S266, _S273, &_S274);
            path_0 = _S275;
        }
        if(path_0)
        {
            path_0 = true;
        }
        else
        {
            float _S276 = _S262.x;
            float _S277 = _S262.z;
            thread IlPlace_0 _S278 = _S267;
            bool _S279 = il_crater_0(outcome_4, _S265, _S276, _S277, &_S278);
            path_0 = _S279;
        }
        if(path_0)
        {
            uint _S280 = w_marks_0(kernelContext_63);
            *(kernelContext_63->work_0+(_S280 + k_13)) = _S264.launch_0;
        }
    }
    if(_S269)
    {
        uint _S281 = w_carry_0(kernelContext_63);
        *(kernelContext_63->work_0+(_S281 + k_13)) = _S258 + 1U;
        uint _S282 = a_il_0(_S258, kernelContext_63);
        add64_0(_S282 + 2U, (float4(*(kernelContext_63->chunks_0+4U * k_13)) ).w, kernelContext_63->params_0->scale_m_0, kernelContext_63);
    }
    return;
}

struct JointMaterial_0
{
    float4 strength_0;
    float4 energy_0;
    float4 dif_0;
    float4 misc_0;
    uint4 kind_flags_0;
};

float dif_factor_0(const JointMaterial_0 thread* mat_0, float strain_rate_0)
{
    float r_16 = abs(strain_rate_0);
    float4 _S283 = mat_0->dif_0;
    float ref_0 = mat_0->dif_0.x;
    if(r_16 <= ref_0)
    {
        return 1.0f;
    }
    float _S284 = _S283.z;
    float f_0;
    if(r_16 <= _S284)
    {
        float _S285 = (metal::fast::divide((r_16), (ref_0)));
        float _S286 = (metal::fast::pow((_S285), (_S283.y)));
        f_0 = _S286;
    }
    else
    {
        float _S287 = (metal::fast::divide((_S284), (ref_0)));
        float _S288 = (metal::fast::pow((_S287), (_S283.y)));
        float _S289 = (metal::fast::divide((r_16), (_S284)));
        float _S290 = (metal::fast::pow((_S289), (_S283.w)));
        f_0 = _S288 * _S290;
    }
    return clamp(f_0, 1.0f, mat_0->misc_0.x);
}

void il_impulse_0(uint b_20, uint sb_0, float m_shot_0, float3 contact_8, float3 d_10, float j_0, KernelContext_0 thread* kernelContext_64)
{
    float3 jr_0 = to_rubble_0(d_10) * float3(j_0) ;
    uint at_3 = 7U * b_20;
    float inv_mass_1 = (float4(*(kernelContext_64->bodies_0+at_3)) ).w;
    float3 _S291 = jr_0 * float3(inv_mass_1) ;
    float3 _S292 = float3(0.0f) ;
    float3 dw_0;
    if(inv_mass_1 > 0.0f)
    {
        Quat_0 q_10 = quat_of_0(float4(*(kernelContext_64->bodies_0+(at_3 + 1U))) );
        float3 r_17 = to_rubble_0(contact_8) - (float4(*(kernelContext_64->bodies_0+at_3)) ).xyz;
        float3 _S293 = (float4(*(kernelContext_64->bodies_0+(at_3 + 2U))) ).xyz;
        thread Quat_0 _S294 = q_10;
        Quat_0 _S295 = conj_0(&_S294);
        float3 _S296 = cross(r_17, jr_0);
        thread Quat_0 _S297 = _S295;
        float3 _S298 = rotate_0(&_S297, _S296);
        float3 _S299 = _S293 * _S298;
        thread Quat_0 _S300 = q_10;
        float3 _S301 = rotate_0(&_S300, _S299);
        dw_0 = _S301;
    }
    else
    {
        dw_0 = _S292;
    }
    uint region_1 = 0U;
    for(;;)
    {
        if(region_1 < 2U)
        {
        }
        else
        {
            break;
        }
        uint s_at_1 = 7U * (sb_0 + region_1 * kernelContext_64->params_0->max_bodies_0) + 3U;
        (*(kernelContext_64->bodies_0+s_at_1)).xyz = (float4(*(kernelContext_64->bodies_0+s_at_1)) ).xyz - jr_0 / float3(m_shot_0) ;
        uint w_at_0 = 7U * (b_20 + region_1 * kernelContext_64->params_0->max_bodies_0);
        uint _S302 = w_at_0 + 3U;
        (*(kernelContext_64->bodies_0+_S302)).xyz = (float4(*(kernelContext_64->bodies_0+_S302)) ).xyz + _S291;
        uint _S303 = w_at_0 + 4U;
        (*(kernelContext_64->bodies_0+_S303)).xyz = (float4(*(kernelContext_64->bodies_0+_S303)) ).xyz + dw_0;
        region_1 = region_1 + 1U;
    }
    return;
}

void il_strike_0(uint b_21, KernelContext_0 thread* kernelContext_65)
{
    bool damage_0;
    if(b_21 >= (kernelContext_65->params_0->body_count_0))
    {
        damage_0 = true;
    }
    else
    {
        bool _S304 = il_struck_0(b_21, kernelContext_65);
        damage_0 = !_S304;
    }
    if(damage_0)
    {
        return;
    }
    float _S305 = il_t_in_0(b_21, kernelContext_65);
    uint _S306 = il_entry_0(b_21, kernelContext_65);
    thread float3 contact_9;
    thread float3 d_11;
    thread float speed_7;
    il_path_0(b_21, &contact_9, &d_11, &speed_7, kernelContext_65);
    IlStriker_0 _S307 = il_striker_0(b_21, kernelContext_65);
    float _S308 = max(_S307.radius_0, 0.00100000004749745f);
    if((_S307.launch_0) != 0U)
    {
        uint _S309 = w_marks_0(kernelContext_65);
        damage_0 = (*(kernelContext_65->work_0+(_S309 + _S306))) == (_S307.launch_0);
    }
    else
    {
        damage_0 = false;
    }
    if(damage_0)
    {
        uint _S310 = lp_body_0(b_21, kernelContext_65);
        packed_float4 _S311 = packed_float4(float4(0.0f) ) ;
        *(kernelContext_65->lp_0+_S310) = _S311;
        *(kernelContext_65->lp_0+(_S310 + 1U)) = _S311;
        return;
    }
    uint _S312 = a_il_0(b_21, kernelContext_65);
    uint _S313 = atomic_load_explicit(kernelContext_65->atom_0+_S312, memory_order_relaxed);
    float _S314 = max((as_type<float>((_S313))) - _S308, 9.99999997475242708e-07f);
    uint o_2 = kernelContext_65->params_0->ext_chunks_0 + 4U * _S306;
    float4 _S315 = float4(*(kernelContext_65->ext_0+(o_2 + 1U))) ;
    thread JointMaterial_0 dm_0;
    float4 _S316 = float4(0.0f) ;
    (&dm_0)->strength_0 = _S316;
    (&dm_0)->energy_0 = _S316;
    (&dm_0)->dif_0 = float4(*(kernelContext_65->ext_0+(o_2 + 2U))) ;
    float4 _S317 = float4(*(kernelContext_65->ext_0+(o_2 + 3U))) ;
    float _S318 = _S317.x;
    (&dm_0)->misc_0 = float4(_S318, 0.0f, 0.0f, 0.0f);
    (&dm_0)->kind_flags_0 = uint4(0U) ;
    float nu_0 = _S317.y;
    float e_target_0 = _S317.z / (1.0f - nu_0 * nu_0);
    float e_star_0 = 1.0f / (1.0f / _S307.modulus_0 + 1.0f / e_target_0);
    float _S319 = max(speed_7, 0.00100000004749745f);
    float _S320 = sqrt(_S308);
    float h0_0 = pow(15.0f * _S307.m_eff_0 * _S319 * _S319 / (16.0f * e_star_0 * _S320), 0.40000000596046448f);
    float t_c_0 = 2.94000005722045898f * h0_0 / _S319;
    float force_0 = 1.33333337306976318f * e_star_0 * _S320 * pow(h0_0, 1.5f);
    float a_3 = sqrt(_S308 * h0_0);
    float p0_0 = 3.0f * force_0 / (6.28318548202514648f * a_3 * a_3);
    float ring_0 = (1.0f - 2.0f * nu_0) * p0_0 / 3.0f;
    float k_14;
    if(_S318 > 0.0f)
    {
        float _S321 = _S319 / _S314;
        thread JointMaterial_0 _S322 = dm_0;
        float _S323 = dif_factor_0(&_S322, _S321);
        k_14 = _S323;
    }
    else
    {
        k_14 = 1.0f;
    }
    float ft_0 = k_14 * _S315.y;
    float fc_0 = k_14 * _S315.z;
    float tau_0 = k_14 * _S315.w;
    if(p0_0 > fc_0)
    {
        damage_0 = true;
    }
    else
    {
        damage_0 = ring_0 > ft_0;
    }
    float _S324 = fc_0 * (3.14159274101257324f * _S308 * _S308);
    float _S325 = min(_S324 * _S314, 1.57079637050628662f * (2.0f * _S308 + _S314) * _S314 * _S314 * tau_0);
    float _S326 = 2.0f * _S325;
    float v_bl_0 = sqrt(_S326 / _S307.m_eff_0);
    bool perforate_0;
    if(damage_0)
    {
        perforate_0 = _S319 >= v_bl_0;
    }
    else
    {
        perforate_0 = false;
    }
    float r2_0 = _S308 + _S314;
    float _S327 = _S315.x;
    float plug_0 = _S327 * 3.14159274101257324f * _S314 / 3.0f * (_S308 * _S308 + _S308 * r2_0 + r2_0 * r2_0);
    float v_res_0;
    if(perforate_0)
    {
        v_res_0 = _S307.mass_0 / (_S307.mass_0 + plug_0) * sqrt(max(_S319 * _S319 - v_bl_0 * v_bl_0, 0.0f));
    }
    else
    {
        v_res_0 = 0.0f;
    }
    bool spall_0;
    if(damage_0)
    {
        spall_0 = !perforate_0;
    }
    else
    {
        spall_0 = false;
    }
    float depth_1;
    if(spall_0)
    {
        depth_1 = min(0.5f * _S307.m_eff_0 * _S319 * _S319 / _S324, _S314);
    }
    else
    {
        depth_1 = 0.0f;
    }
    bool crater_0 = depth_1 > a_3;
    float c_3 = sqrt(e_target_0 / _S327);
    float z_t_0 = _S327 * c_3;
    float rho_p_0 = _S307.mass_0 / (4.18879032135009766f * _S308 * _S308 * _S308);
    float z_p_0 = rho_p_0 * sqrt(_S307.modulus_0 / rho_p_0);
    float mean_pressure_0 = force_0 / (3.14159274101257324f * a_3 * a_3);
    float _S328 = min(min(z_t_0 * _S319 * z_p_0 / (z_p_0 + z_t_0), mean_pressure_0), fc_0);
    float source_radius_0;
    if(mean_pressure_0 > fc_0)
    {
        source_radius_0 = max(a_3, _S308);
    }
    else
    {
        source_radius_0 = a_3;
    }
    float pulse_0 = c_3 * t_c_0;
    float back_0 = _S328 * min(source_radius_0 / _S314, 1.0f) * min(2.0f * _S314 / pulse_0, 1.0f);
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
    float scab_1;
    if(spall_0)
    {
        scab_1 = 0.5f * min(pulse_0, _S314);
    }
    else
    {
        scab_1 = 0.0f;
    }
    uint region_2;
    if(damage_0)
    {
        region_2 = 1U;
    }
    else
    {
        region_2 = 0U;
    }
    uint _S329;
    if(crater_0)
    {
        _S329 = 2U;
    }
    else
    {
        _S329 = 0U;
    }
    uint _S330 = region_2 | _S329;
    if(spall_0)
    {
        region_2 = 4U;
    }
    else
    {
        region_2 = 0U;
    }
    uint _S331 = _S330 | region_2;
    if(perforate_0)
    {
        region_2 = 8U;
    }
    else
    {
        region_2 = 0U;
    }
    uint outcome_5 = _S331 | region_2;
    uint _S332 = lp_body_0(b_21, kernelContext_65);
    *(kernelContext_65->lp_0+_S332) = packed_float4(float4(_S314, v_bl_0, v_res_0, (as_type<float>((outcome_5))))) ;
    packed_float4 device* _S333 = kernelContext_65->lp_0+(_S332 + 1U);
    if(crater_0)
    {
        k_14 = depth_1;
    }
    else
    {
        k_14 = 0.0f;
    }
    *_S333 = packed_float4(float4(k_14, scab_1, a_3, _S325)) ;
    if(perforate_0)
    {
        uint _S334 = a_counters_1(kernelContext_65);
        uint _S335 = atomic_fetch_add_explicit(kernelContext_65->atom_0+(_S334 + 14U), 1U, memory_order_relaxed);
    }
    else
    {
        if(spall_0)
        {
            uint _S336 = a_counters_1(kernelContext_65);
            uint _S337 = atomic_fetch_add_explicit(kernelContext_65->atom_0+(_S336 + 13U), 1U, memory_order_relaxed);
        }
        else
        {
            if(crater_0)
            {
                uint _S338 = a_counters_1(kernelContext_65);
                uint _S339 = atomic_fetch_add_explicit(kernelContext_65->atom_0+(_S338 + 12U), 1U, memory_order_relaxed);
            }
            else
            {
                uint _S340 = a_counters_1(kernelContext_65);
                uint _S341 = atomic_fetch_add_explicit(kernelContext_65->atom_0+(_S340 + 11U), 1U, memory_order_relaxed);
            }
        }
    }
    if(perforate_0)
    {
        if((kernelContext_65->params_0->fracture_work_0) != 0U)
        {
            il_impulse_0(b_21, _S307.body_0, _S307.mass_0, contact_9, d_11, _S307.m_eff_0 * (_S319 - sqrt(max(_S319 * _S319 - _S326 / _S307.m_eff_0, 0.0f))), kernelContext_65);
        }
    }
    else
    {
        if(damage_0)
        {
            il_impulse_0(b_21, _S307.body_0, _S307.mass_0, contact_9, d_11, _S307.m_eff_0 * _S319, kernelContext_65);
            float3 _S342 = to_rubble_0(d_11) * float3((_S319 * clamp(_S305, 0.0f, kernelContext_65->params_0->dt_0))) ;
            region_2 = 0U;
            for(;;)
            {
                if(region_2 < 2U)
                {
                }
                else
                {
                    break;
                }
                uint _S343 = 7U * (_S307.body_0 + region_2 * kernelContext_65->params_0->max_bodies_0);
                (*(kernelContext_65->bodies_0+_S343)).xyz = (float4(*(kernelContext_65->bodies_0+_S343)) ).xyz + _S342;
                region_2 = region_2 + 1U;
            }
        }
    }
    return;
}

uint group_uniform_0(uint value_1, uint thread_0)
{
    return value_1;
}

float group_uniform_float_0(float value_2, uint thread_1)
{
    return value_2;
}

void il_run_0(uint b_22, uint i_2, KernelContext_0 thread* kernelContext_66)
{
    bool _S344 = il_struck_0(b_22, kernelContext_66);
    uint r_18;
    if(_S344)
    {
        r_18 = 1U;
    }
    else
    {
        r_18 = 0U;
    }
    if((group_uniform_0(r_18, i_2)) == 0U)
    {
        return;
    }
    IlStriker_0 _S345 = il_striker_0(b_22, kernelContext_66);
    float _S346 = 0.00100000004749745f + 0.01999999955296516f * _S345.radius_0;
    uint _S347 = a_il_0(b_22, kernelContext_66);
    uint _S348 = atomic_load_explicit(kernelContext_66->atom_0+(_S347 + 4U), memory_order_relaxed);
    uint count_0 = atomic_load_explicit(kernelContext_66->atom_0+(_S347 + 1U), memory_order_relaxed);
    uint _S349 = atomic_load_explicit(kernelContext_66->atom_0+_S347, memory_order_relaxed);
    uint rounds_0 = group_uniform_0(count_0, i_2);
    float end_0 = group_uniform_float_0((as_type<float>((_S349))), i_2);
    r_18 = 0U;
    for(;;)
    {
        if(r_18 <= rounds_0)
        {
        }
        else
        {
            break;
        }
        float best_0 = end_0;
        uint j_1 = i_2;
        for(;;)
        {
            if(j_1 < count_0)
            {
            }
            else
            {
                break;
            }
            uint _S350 = w_il_tube_0(kernelContext_66);
            uint at_4 = _S350 + 2U * (_S348 + j_1);
            if((as_type<float>((*(kernelContext_66->work_0+at_4)))) <= (end_0 + _S346))
            {
                best_0 = max(best_0, (as_type<float>((*(kernelContext_66->work_0+(at_4 + 1U))))));
            }
            j_1 = j_1 + 64U;
        }
        (*kernelContext_66->g_il_best_0)[i_2] = best_0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint step_1 = 32U;
        for(;;)
        {
            if(step_1 > 0U)
            {
            }
            else
            {
                break;
            }
            if(i_2 < step_1)
            {
                (*kernelContext_66->g_il_best_0)[i_2] = max((*kernelContext_66->g_il_best_0)[i_2], (*kernelContext_66->g_il_best_0)[i_2 + step_1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            step_1 = step_1 >> 1U;
        }
        float next_0 = group_uniform_float_0((*kernelContext_66->g_il_best_0)[int(0)], i_2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!(next_0 > end_0))
        {
            break;
        }
        uint _S351 = r_18 + 1U;
        end_0 = next_0;
        r_18 = _S351;
    }
    if(i_2 == 0U)
    {
        atomic_store_explicit(kernelContext_66->atom_0+_S347, (as_type<uint>((end_0))), memory_order_relaxed);
        if(r_18 > rounds_0)
        {
            uint _S352 = a_counters_1(kernelContext_66);
            uint _S353 = atomic_fetch_or_explicit(kernelContext_66->atom_0+(_S352 + 3U), 256U, memory_order_relaxed);
        }
    }
    return;
}

void il_tube_collect_0(uint k_15, KernelContext_0 thread* kernelContext_67)
{
    thread uint b_23;
    thread float2 t_3;
    bool _S354 = il_tube_0(k_15, &b_23, &t_3, kernelContext_67);
    if(!_S354)
    {
        return;
    }
    uint _S355 = w_il_tube_0(kernelContext_67);
    uint _S356 = a_il_0(b_23, kernelContext_67);
    uint _S357 = atomic_load_explicit(kernelContext_67->atom_0+(_S356 + 4U), memory_order_relaxed);
    uint _S358 = a_il_0(b_23, kernelContext_67);
    uint _S359 = atomic_fetch_add_explicit(kernelContext_67->atom_0+(_S358 + 5U), 1U, memory_order_relaxed);
    uint at_5 = _S355 + 2U * (_S357 + _S359);
    *(kernelContext_67->work_0+at_5) = (as_type<uint>((t_3.x)));
    *(kernelContext_67->work_0+(at_5 + 1U)) = (as_type<uint>((t_3.y)));
    return;
}

uint a_il_cursor_1(KernelContext_0 thread* kernelContext_68)
{
    uint _S360 = a_first_0(0U, kernelContext_68);
    return _S360 + 1024U;
}

void il_tube_base_0(uint b_24, KernelContext_0 thread* kernelContext_69)
{
    bool _S361;
    if(b_24 < (kernelContext_69->params_0->body_count_0))
    {
        bool _S362 = il_struck_0(b_24, kernelContext_69);
        _S361 = _S362;
    }
    else
    {
        _S361 = false;
    }
    if(_S361)
    {
        uint _S363 = a_il_0(b_24, kernelContext_69);
        atomic<uint> device* _S364 = kernelContext_69->atom_0+(_S363 + 4U);
        uint _S365 = a_il_cursor_1(kernelContext_69);
        atomic<uint> device* _S366 = kernelContext_69->atom_0+_S365;
        uint _S367 = atomic_load_explicit(kernelContext_69->atom_0+(_S363 + 1U), memory_order_relaxed);
        uint _S368 = atomic_fetch_add_explicit(_S366, _S367, memory_order_relaxed);
        atomic_store_explicit(_S364, _S368, memory_order_relaxed);
    }
    return;
}

void il_tube_count_0(uint k_16, KernelContext_0 thread* kernelContext_70)
{
    thread uint b_25;
    thread float2 t_4;
    bool _S369 = il_tube_0(k_16, &b_25, &t_4, kernelContext_70);
    if(_S369)
    {
        uint _S370 = a_il_0(b_25, kernelContext_70);
        uint _S371 = atomic_fetch_add_explicit(kernelContext_70->atom_0+(_S370 + 1U), 1U, memory_order_relaxed);
    }
    return;
}

void il_begin_0(uint b_26, KernelContext_0 thread* kernelContext_71)
{
    bool _S372;
    if(b_26 >= (kernelContext_71->params_0->body_count_0))
    {
        _S372 = true;
    }
    else
    {
        bool _S373 = il_struck_0(b_26, kernelContext_71);
        _S372 = !_S373;
    }
    if(_S372)
    {
        return;
    }
    thread float3 contact_10;
    thread float3 d_12;
    thread float speed_8;
    il_path_0(b_26, &contact_10, &d_12, &speed_8, kernelContext_71);
    uint _S374 = il_entry_0(b_26, kernelContext_71);
    IlStriker_0 _S375 = il_striker_0(b_26, kernelContext_71);
    float2 _S376 = il_interval_0(_S374, contact_10, d_12, _S375.radius_0, kernelContext_71);
    uint _S377 = a_il_0(b_26, kernelContext_71);
    atomic_store_explicit(kernelContext_71->atom_0+_S377, (as_type<uint>((max(_S376.y, 0.0f)))), memory_order_relaxed);
    uint i_3 = 1U;
    for(;;)
    {
        if(i_3 < 6U)
        {
        }
        else
        {
            break;
        }
        atomic_store_explicit(kernelContext_71->atom_0+(_S377 + i_3), 0U, memory_order_relaxed);
        i_3 = i_3 + 1U;
    }
    return;
}

void il_breaks_1(uint i_4, KernelContext_0 thread* kernelContext_72)
{
    bool cut_1;
    if(i_4 >= (kernelContext_72->params_0->bond_count_0))
    {
        cut_1 = true;
    }
    else
    {
        uint _S378 = w_alive_0(kernelContext_72);
        cut_1 = (*(kernelContext_72->work_0+(_S378 + i_4))) == 0U;
    }
    if(cut_1)
    {
        return;
    }
    uint4 _S379 = uint4(*(kernelContext_72->bonds_0+i_4)) ;
    uint _S380 = _S379.x;
    uint _S381 = body_of_0(_S380, kernelContext_72);
    bool _S382 = il_struck_1(_S381, kernelContext_72);
    if(!_S382)
    {
        return;
    }
    uint _S383 = lp_body_0(_S381, kernelContext_72);
    float4 _S384 = float4(*(kernelContext_72->lp_0+_S383)) ;
    float4 _S385 = float4(*(kernelContext_72->lp_0+(_S383 + 1U))) ;
    uint outcome_6 = (as_type<uint>((_S384.w)));
    if((outcome_6 & 14U) == 0U)
    {
        return;
    }
    thread float3 contact_11;
    thread float3 d_13;
    thread float speed_9;
    il_path_1(_S381, &contact_11, &d_13, &speed_9, kernelContext_72);
    uint _S386 = il_entry_1(_S381, kernelContext_72);
    IlStriker_0 _S387 = il_striker_1(_S381, kernelContext_72);
    float _S388 = max(_S387.radius_0, 0.00100000004749745f);
    float h_4 = _S384.x;
    IlPlace_0 _S389 = il_place_0(_S380, _S386, contact_11, d_13, _S388, h_4, kernelContext_72);
    IlPlace_0 _S390 = il_place_0(_S379.y, _S386, contact_11, d_13, _S388, h_4, kernelContext_72);
    thread IlPlace_0 _S391 = _S389;
    bool _S392 = il_plug_0(outcome_6, _S388, h_4, &_S391);
    thread IlPlace_0 _S393 = _S390;
    bool _S394 = il_plug_0(outcome_6, _S388, h_4, &_S393);
    if(_S392 != _S394)
    {
        cut_1 = true;
    }
    else
    {
        float _S395 = _S385.y;
        thread IlPlace_0 _S396 = _S389;
        bool _S397 = il_scab_0(outcome_6, _S388, h_4, _S395, &_S396);
        thread IlPlace_0 _S398 = _S390;
        bool _S399 = il_scab_0(outcome_6, _S388, h_4, _S395, &_S398);
        cut_1 = _S397 != _S399;
    }
    if(cut_1)
    {
        cut_1 = true;
    }
    else
    {
        float _S400 = _S385.x;
        float _S401 = _S385.z;
        thread IlPlace_0 _S402 = _S389;
        bool _S403 = il_crater_0(outcome_6, _S388, _S400, _S401, &_S402);
        cut_1 = _S403;
    }
    if(cut_1)
    {
        cut_1 = true;
    }
    else
    {
        float _S404 = _S385.x;
        float _S405 = _S385.z;
        thread IlPlace_0 _S406 = _S390;
        bool _S407 = il_crater_0(outcome_6, _S388, _S404, _S405, &_S406);
        cut_1 = _S407;
    }
    if(cut_1)
    {
        uint _S408 = w_alive_0(kernelContext_72);
        *(kernelContext_72->work_0+(_S408 + i_4)) = 0U;
        uint _S409 = a_dirty_0(kernelContext_72);
        uint _S410 = atomic_fetch_or_explicit(kernelContext_72->atom_0+(_S409 + _S381), 1U, memory_order_relaxed);
        uint _S411 = a_counters_1(kernelContext_72);
        uint _S412 = atomic_fetch_add_explicit(kernelContext_72->atom_0+_S411, 1U, memory_order_relaxed);
        uint _S413 = atomic_fetch_add_explicit(kernelContext_72->atom_0+(_S411 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_4, kernelContext_72);
    }
    return;
}

void il_carry_1(uint k_17, KernelContext_0 thread* kernelContext_73)
{
    if(k_17 >= (kernelContext_73->params_0->chunk_count_0))
    {
        return;
    }
    uint _S414 = w_carry_0(kernelContext_73);
    uint _S415 = _S414 + k_17;
    uint device* _S416 = kernelContext_73->work_0+_S415;
    uint c_4 = *_S416;
    if((*_S416) == 0U)
    {
        return;
    }
    *(kernelContext_73->work_0+_S415) = 0U;
    uint b0_1 = c_4 - 1U;
    bool _S417 = il_struck_1(b0_1, kernelContext_73);
    if(!_S417)
    {
        return;
    }
    thread float3 contact_12;
    thread float3 d_14;
    thread float speed_10;
    il_path_1(b0_1, &contact_12, &d_14, &speed_10, kernelContext_73);
    float3 dr_1 = to_rubble_0(d_14);
    IlStriker_0 _S418 = il_striker_1(b0_1, kernelContext_73);
    uint _S419 = a_il_0(b0_1, kernelContext_73);
    float _S420 = read64_0(_S419 + 2U, kernelContext_73->params_0->scale_m_0, kernelContext_73);
    float3 v_wall_1 = (float4(*(kernelContext_73->bodies_0+(7U * b0_1 + 3U))) ).xyz;
    uint _S421 = 7U * _S418.body_0;
    float3 v_shot_1 = (float4(*(kernelContext_73->bodies_0+(_S421 + 3U))) ).xyz;
    float closing_1 = dot(v_shot_1 - v_wall_1, dr_1);
    float v_r_1 = _S418.mass_0 * closing_1 / (_S418.mass_0 + _S420);
    float3 _S422 = v_shot_1 + dr_1 * float3((v_r_1 - closing_1)) ;
    float3 _S423 = v_wall_1 + dr_1 * float3(v_r_1) ;
    float _S424 = il_t_in_1(b0_1, kernelContext_73);
    float3 _S425 = (float4(*(kernelContext_73->bodies_0+_S421)) ).xyz + dr_1 * float3(((speed_10 - v_r_1) * clamp(_S424, 0.0f, kernelContext_73->params_0->dt_0))) ;
    uint _S426 = body_of_0(k_17, kernelContext_73);
    uint region_3 = 0U;
    for(;;)
    {
        if(region_3 < 2U)
        {
        }
        else
        {
            break;
        }
        uint s_at_2 = 7U * (_S418.body_0 + region_3 * kernelContext_73->params_0->max_bodies_0);
        (*(kernelContext_73->bodies_0+s_at_2)).xyz = _S425;
        (*(kernelContext_73->bodies_0+(s_at_2 + 3U))).xyz = _S422;
        (*(kernelContext_73->bodies_0+(7U * (_S426 + region_3 * kernelContext_73->params_0->max_bodies_0) + 3U))).xyz = _S423;
        region_3 = region_3 + 1U;
    }
    return;
}

void il_mark_1(uint k_18, KernelContext_0 thread* kernelContext_74)
{
    if(k_18 >= (kernelContext_74->params_0->chunk_count_0))
    {
        return;
    }
    uint _S427 = body_of_0(k_18, kernelContext_74);
    bool _S428 = il_struck_1(_S427, kernelContext_74);
    if(!_S428)
    {
        return;
    }
    uint _S429 = lp_body_0(_S427, kernelContext_74);
    float4 _S430 = float4(*(kernelContext_74->lp_0+_S429)) ;
    float4 _S431 = float4(*(kernelContext_74->lp_0+(_S429 + 1U))) ;
    uint outcome_7 = (as_type<uint>((_S430.w)));
    if((outcome_7 & 14U) == 0U)
    {
        return;
    }
    thread float3 contact_13;
    thread float3 d_15;
    thread float speed_11;
    il_path_1(_S427, &contact_13, &d_15, &speed_11, kernelContext_74);
    uint _S432 = il_entry_1(_S427, kernelContext_74);
    IlStriker_0 _S433 = il_striker_1(_S427, kernelContext_74);
    float _S434 = max(_S433.radius_0, 0.00100000004749745f);
    float _S435 = _S430.x;
    IlPlace_0 _S436 = il_place_0(k_18, _S432, contact_13, d_15, _S434, _S435, kernelContext_74);
    thread IlPlace_0 _S437 = _S436;
    bool _S438 = il_plug_0(outcome_7, _S434, _S435, &_S437);
    if((_S433.launch_0) != 0U)
    {
        float2 _S439 = il_interval_0(k_18, contact_13 - d_15 * float3(_S433.bound_0) , d_15, _S433.bound_0, kernelContext_74);
        float _S440 = _S439.x;
        float _S441 = _S439.y;
        bool path_1;
        if(_S440 <= _S441)
        {
            path_1 = _S440 <= (_S435 + 2.0f * _S433.bound_0);
        }
        else
        {
            path_1 = false;
        }
        if(path_1)
        {
            path_1 = _S441 >= 0.0f;
        }
        else
        {
            path_1 = false;
        }
        if(_S438)
        {
            path_1 = true;
        }
        if(path_1)
        {
            path_1 = true;
        }
        else
        {
            float _S442 = _S431.y;
            thread IlPlace_0 _S443 = _S436;
            bool _S444 = il_scab_0(outcome_7, _S434, _S435, _S442, &_S443);
            path_1 = _S444;
        }
        if(path_1)
        {
            path_1 = true;
        }
        else
        {
            float _S445 = _S431.x;
            float _S446 = _S431.z;
            thread IlPlace_0 _S447 = _S436;
            bool _S448 = il_crater_0(outcome_7, _S434, _S445, _S446, &_S447);
            path_1 = _S448;
        }
        if(path_1)
        {
            uint _S449 = w_marks_0(kernelContext_74);
            *(kernelContext_74->work_0+(_S449 + k_18)) = _S433.launch_0;
        }
    }
    if(_S438)
    {
        uint _S450 = w_carry_0(kernelContext_74);
        *(kernelContext_74->work_0+(_S450 + k_18)) = _S427 + 1U;
        uint _S451 = a_il_0(_S427, kernelContext_74);
        add64_0(_S451 + 2U, (float4(*(kernelContext_74->chunks_0+4U * k_18)) ).w, kernelContext_74->params_0->scale_m_0, kernelContext_74);
    }
    return;
}

bool dirty_0(uint body_1, KernelContext_0 thread* kernelContext_75)
{
    uint _S452 = a_dirty_0(kernelContext_75);
    uint _S453 = atomic_load_explicit(kernelContext_75->atom_0+(_S452 + body_1), memory_order_relaxed);
    return _S453 != 0U;
}

uint w_cs_list_0(KernelContext_0 thread* kernelContext_76)
{
    uint _S454 = w_carry_0(kernelContext_76);
    return _S454 + kernelContext_76->params_0->chunk_count_0;
}

uint w_cs_bodies_0(KernelContext_0 thread* kernelContext_77)
{
    uint _S455 = w_cs_list_0(kernelContext_77);
    return _S455 + kernelContext_77->params_0->chunk_count_0;
}

void gi_record_0(uint b_27, uint entry_2, float3 contact_14, float3 d_16, float v_9, float j_2, float tau_1, float local_0, KernelContext_0 thread* kernelContext_78)
{
    bool _S456 = dirty_0(b_27, kernelContext_78);
    if(_S456)
    {
        return;
    }
    uint _S457 = lp_body_0(b_27, kernelContext_78);
    *(kernelContext_78->lp_0+(_S457 + 2U)) = packed_float4(float4(contact_14, 3.14159274101257324f * j_2 / (2.0f * max(tau_1, 9.99999971718068537e-10f)))) ;
    *(kernelContext_78->lp_0+(_S457 + 3U)) = packed_float4(float4(d_16, v_9)) ;
    *(kernelContext_78->lp_0+(_S457 + 4U)) = packed_float4(float4(local_0, 0.0f, 0.0f, 0.0f)) ;
    *(kernelContext_78->lp_0+(_S457 + 6U)) = packed_float4(float4(0.0f, 0.0f, tau_1, 0.0f)) ;
    uint _S458 = a_cs_0(b_27, kernelContext_78);
    atomic_store_explicit(kernelContext_78->atom_0+(_S458 + 1U), entry_2 + 1U, memory_order_relaxed);
    uint _S459 = atomic_exchange_explicit(kernelContext_78->atom_0+(_S458 + 8U), 1U, memory_order_relaxed);
    if(_S459 == 0U)
    {
        uint _S460 = w_cs_bodies_0(kernelContext_78);
        uint _S461 = a_counters_1(kernelContext_78);
        uint _S462 = atomic_fetch_add_explicit(kernelContext_78->atom_0+(_S461 + 18U), 1U, memory_order_relaxed);
        *(kernelContext_78->work_0+(_S460 + _S462)) = b_27;
    }
    return;
}

void il_strike_1(uint b_28, KernelContext_0 thread* kernelContext_79)
{
    bool damage_1;
    if(b_28 >= (kernelContext_79->params_0->body_count_0))
    {
        damage_1 = true;
    }
    else
    {
        bool _S463 = il_struck_1(b_28, kernelContext_79);
        damage_1 = !_S463;
    }
    if(damage_1)
    {
        return;
    }
    float _S464 = il_t_in_1(b_28, kernelContext_79);
    uint _S465 = il_entry_1(b_28, kernelContext_79);
    thread float3 contact_15;
    thread float3 d_17;
    thread float speed_12;
    il_path_1(b_28, &contact_15, &d_17, &speed_12, kernelContext_79);
    IlStriker_0 _S466 = il_striker_1(b_28, kernelContext_79);
    float _S467 = max(_S466.radius_0, 0.00100000004749745f);
    if((_S466.launch_0) != 0U)
    {
        uint _S468 = w_marks_0(kernelContext_79);
        damage_1 = (*(kernelContext_79->work_0+(_S468 + _S465))) == (_S466.launch_0);
    }
    else
    {
        damage_1 = false;
    }
    if(damage_1)
    {
        uint _S469 = lp_body_0(b_28, kernelContext_79);
        packed_float4 _S470 = packed_float4(float4(0.0f) ) ;
        *(kernelContext_79->lp_0+_S469) = _S470;
        *(kernelContext_79->lp_0+(_S469 + 1U)) = _S470;
        return;
    }
    uint _S471 = a_il_0(b_28, kernelContext_79);
    uint _S472 = atomic_load_explicit(kernelContext_79->atom_0+_S471, memory_order_relaxed);
    float _S473 = max((as_type<float>((_S472))) - _S467, 9.99999997475242708e-07f);
    if(!(_S464 > 0.0f))
    {
        uint _S474 = lp_body_0(b_28, kernelContext_79);
        *(kernelContext_79->lp_0+_S474) = packed_float4(float4(_S473, 0.0f, 0.0f, 0.0f)) ;
        *(kernelContext_79->lp_0+(_S474 + 1U)) = packed_float4(float4(0.0f) ) ;
        return;
    }
    uint o_3 = kernelContext_79->params_0->ext_chunks_0 + 4U * _S465;
    float4 _S475 = float4(*(kernelContext_79->ext_0+(o_3 + 1U))) ;
    thread JointMaterial_0 dm_1;
    float4 _S476 = float4(0.0f) ;
    (&dm_1)->strength_0 = _S476;
    (&dm_1)->energy_0 = _S476;
    (&dm_1)->dif_0 = float4(*(kernelContext_79->ext_0+(o_3 + 2U))) ;
    float4 _S477 = float4(*(kernelContext_79->ext_0+(o_3 + 3U))) ;
    float _S478 = _S477.x;
    (&dm_1)->misc_0 = float4(_S478, 0.0f, 0.0f, 0.0f);
    (&dm_1)->kind_flags_0 = uint4(0U) ;
    float nu_1 = _S477.y;
    float e_target_1 = _S477.z / (1.0f - nu_1 * nu_1);
    float e_star_1 = 1.0f / (1.0f / _S466.modulus_0 + 1.0f / e_target_1);
    float _S479 = max(speed_12, 0.00100000004749745f);
    float _S480 = sqrt(_S467);
    float h0_1 = pow(15.0f * _S466.m_eff_0 * _S479 * _S479 / (16.0f * e_star_1 * _S480), 0.40000000596046448f);
    float t_c_1 = 2.94000005722045898f * h0_1 / _S479;
    float force_1 = 1.33333337306976318f * e_star_1 * _S480 * pow(h0_1, 1.5f);
    float a_4 = sqrt(_S467 * h0_1);
    float p0_1 = 3.0f * force_1 / (6.28318548202514648f * a_4 * a_4);
    float ring_1 = (1.0f - 2.0f * nu_1) * p0_1 / 3.0f;
    float k_19;
    if(_S478 > 0.0f)
    {
        float _S481 = _S479 / _S473;
        thread JointMaterial_0 _S482 = dm_1;
        float _S483 = dif_factor_0(&_S482, _S481);
        k_19 = _S483;
    }
    else
    {
        k_19 = 1.0f;
    }
    float ft_1 = k_19 * _S475.y;
    float fc_1 = k_19 * _S475.z;
    float tau_2 = k_19 * _S475.w;
    if(p0_1 > fc_1)
    {
        damage_1 = true;
    }
    else
    {
        damage_1 = ring_1 > ft_1;
    }
    float _S484 = fc_1 * (3.14159274101257324f * _S467 * _S467);
    float _S485 = min(_S484 * _S473, 1.57079637050628662f * (2.0f * _S467 + _S473) * _S473 * _S473 * tau_2);
    float _S486 = 2.0f * _S485;
    float v_bl_1 = sqrt(_S486 / _S466.m_eff_0);
    bool perforate_1;
    if(damage_1)
    {
        perforate_1 = _S479 >= v_bl_1;
    }
    else
    {
        perforate_1 = false;
    }
    float r2_1 = _S467 + _S473;
    float _S487 = _S475.x;
    float plug_1 = _S487 * 3.14159274101257324f * _S473 / 3.0f * (_S467 * _S467 + _S467 * r2_1 + r2_1 * r2_1);
    float v_res_1;
    if(perforate_1)
    {
        v_res_1 = _S466.mass_0 / (_S466.mass_0 + plug_1) * sqrt(max(_S479 * _S479 - v_bl_1 * v_bl_1, 0.0f));
    }
    else
    {
        v_res_1 = 0.0f;
    }
    bool spall_1;
    if(damage_1)
    {
        spall_1 = !perforate_1;
    }
    else
    {
        spall_1 = false;
    }
    float depth_2;
    if(spall_1)
    {
        depth_2 = min(0.5f * _S466.m_eff_0 * _S479 * _S479 / _S484, _S473);
    }
    else
    {
        depth_2 = 0.0f;
    }
    bool crater_1 = depth_2 > a_4;
    float c_5 = sqrt(e_target_1 / _S487);
    float z_t_1 = _S487 * c_5;
    float rho_p_1 = _S466.mass_0 / (4.18879032135009766f * _S467 * _S467 * _S467);
    float z_p_1 = rho_p_1 * sqrt(_S466.modulus_0 / rho_p_1);
    float mean_pressure_1 = force_1 / (3.14159274101257324f * a_4 * a_4);
    float _S488 = min(min(z_t_1 * _S479 * z_p_1 / (z_p_1 + z_t_1), mean_pressure_1), fc_1);
    float source_radius_1;
    if(mean_pressure_1 > fc_1)
    {
        source_radius_1 = max(a_4, _S467);
    }
    else
    {
        source_radius_1 = a_4;
    }
    float pulse_1 = c_5 * t_c_1;
    float back_1 = _S488 * min(source_radius_1 / _S473, 1.0f) * min(2.0f * _S473 / pulse_1, 1.0f);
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
    float scab_2;
    if(spall_1)
    {
        scab_2 = 0.5f * min(pulse_1, _S473);
    }
    else
    {
        scab_2 = 0.0f;
    }
    uint region_4;
    if(damage_1)
    {
        region_4 = 1U;
    }
    else
    {
        region_4 = 0U;
    }
    uint _S489;
    if(crater_1)
    {
        _S489 = 2U;
    }
    else
    {
        _S489 = 0U;
    }
    uint _S490 = region_4 | _S489;
    if(spall_1)
    {
        region_4 = 4U;
    }
    else
    {
        region_4 = 0U;
    }
    uint _S491 = _S490 | region_4;
    if(perforate_1)
    {
        region_4 = 8U;
    }
    else
    {
        region_4 = 0U;
    }
    uint outcome_8 = _S491 | region_4;
    uint _S492 = lp_body_0(b_28, kernelContext_79);
    *(kernelContext_79->lp_0+_S492) = packed_float4(float4(_S473, v_bl_1, v_res_1, (as_type<float>((outcome_8))))) ;
    packed_float4 device* _S493 = kernelContext_79->lp_0+(_S492 + 1U);
    if(crater_1)
    {
        k_19 = depth_2;
    }
    else
    {
        k_19 = 0.0f;
    }
    *_S493 = packed_float4(float4(k_19, scab_2, a_4, _S485)) ;
    if(perforate_1)
    {
        uint _S494 = a_counters_1(kernelContext_79);
        uint _S495 = atomic_fetch_add_explicit(kernelContext_79->atom_0+(_S494 + 14U), 1U, memory_order_relaxed);
    }
    else
    {
        if(spall_1)
        {
            uint _S496 = a_counters_1(kernelContext_79);
            uint _S497 = atomic_fetch_add_explicit(kernelContext_79->atom_0+(_S496 + 13U), 1U, memory_order_relaxed);
        }
        else
        {
            if(crater_1)
            {
                uint _S498 = a_counters_1(kernelContext_79);
                uint _S499 = atomic_fetch_add_explicit(kernelContext_79->atom_0+(_S498 + 12U), 1U, memory_order_relaxed);
            }
            else
            {
                uint _S500 = a_counters_1(kernelContext_79);
                uint _S501 = atomic_fetch_add_explicit(kernelContext_79->atom_0+(_S500 + 11U), 1U, memory_order_relaxed);
            }
        }
    }
    if(perforate_1)
    {
        if((kernelContext_79->params_0->fracture_work_0) != 0U)
        {
            il_impulse_0(b_28, _S466.body_0, _S466.mass_0, contact_15, d_17, _S466.m_eff_0 * (_S479 - sqrt(max(_S479 * _S479 - _S486 / _S466.m_eff_0, 0.0f))), kernelContext_79);
        }
    }
    else
    {
        if(damage_1)
        {
            il_impulse_0(b_28, _S466.body_0, _S466.mass_0, contact_15, d_17, _S466.m_eff_0 * _S479, kernelContext_79);
            float3 _S502 = to_rubble_0(d_17) * float3((_S479 * clamp(_S464, 0.0f, kernelContext_79->params_0->dt_0))) ;
            region_4 = 0U;
            for(;;)
            {
                if(region_4 < 2U)
                {
                }
                else
                {
                    break;
                }
                uint _S503 = 7U * (_S466.body_0 + region_4 * kernelContext_79->params_0->max_bodies_0);
                (*(kernelContext_79->bodies_0+_S503)).xyz = (float4(*(kernelContext_79->bodies_0+_S503)) ).xyz + _S502;
                region_4 = region_4 + 1U;
            }
        }
    }
    if((kernelContext_79->params_0->gi_mode_0) != 0U)
    {
        if(damage_1)
        {
            damage_1 = true;
        }
        else
        {
            damage_1 = (kernelContext_79->params_0->cs_sweeps_0) == 0U;
        }
    }
    else
    {
        damage_1 = false;
    }
    if(damage_1)
    {
        float3 _S504 = contact_15;
        float3 _S505 = d_17;
        if(perforate_1)
        {
            k_19 = sqrt(max(_S479 * _S479 - v_bl_1 * v_bl_1, 0.0f));
        }
        else
        {
            k_19 = 0.0f;
        }
        float _S506 = _S466.m_eff_0 * (_S479 - k_19);
        if(perforate_1)
        {
            k_19 = _S473;
        }
        else
        {
            k_19 = depth_2;
        }
        gi_record_0(b_28, _S465, _S504, _S505, _S479, _S506, max(t_c_1, 2.0f * k_19 / max(_S479 + v_res_1, 9.99999971718068537e-10f)), _S473, kernelContext_79);
    }
    return;
}

void il_run_1(uint b_29, uint i_5, KernelContext_0 thread* kernelContext_80)
{
    bool _S507 = il_struck_1(b_29, kernelContext_80);
    uint r_19;
    if(_S507)
    {
        r_19 = 1U;
    }
    else
    {
        r_19 = 0U;
    }
    if((group_uniform_0(r_19, i_5)) == 0U)
    {
        return;
    }
    IlStriker_0 _S508 = il_striker_1(b_29, kernelContext_80);
    float _S509 = 0.00100000004749745f + 0.01999999955296516f * _S508.radius_0;
    uint _S510 = a_il_0(b_29, kernelContext_80);
    uint _S511 = atomic_load_explicit(kernelContext_80->atom_0+(_S510 + 4U), memory_order_relaxed);
    uint count_1 = atomic_load_explicit(kernelContext_80->atom_0+(_S510 + 1U), memory_order_relaxed);
    uint _S512 = atomic_load_explicit(kernelContext_80->atom_0+_S510, memory_order_relaxed);
    uint rounds_1 = group_uniform_0(count_1, i_5);
    float end_1 = group_uniform_float_0((as_type<float>((_S512))), i_5);
    r_19 = 0U;
    for(;;)
    {
        if(r_19 <= rounds_1)
        {
        }
        else
        {
            break;
        }
        float best_1 = end_1;
        uint j_3 = i_5;
        for(;;)
        {
            if(j_3 < count_1)
            {
            }
            else
            {
                break;
            }
            uint _S513 = w_il_tube_0(kernelContext_80);
            uint at_6 = _S513 + 2U * (_S511 + j_3);
            if((as_type<float>((*(kernelContext_80->work_0+at_6)))) <= (end_1 + _S509))
            {
                best_1 = max(best_1, (as_type<float>((*(kernelContext_80->work_0+(at_6 + 1U))))));
            }
            j_3 = j_3 + 64U;
        }
        (*kernelContext_80->g_il_best_0)[i_5] = best_1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint step_2 = 32U;
        for(;;)
        {
            if(step_2 > 0U)
            {
            }
            else
            {
                break;
            }
            if(i_5 < step_2)
            {
                (*kernelContext_80->g_il_best_0)[i_5] = max((*kernelContext_80->g_il_best_0)[i_5], (*kernelContext_80->g_il_best_0)[i_5 + step_2]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            step_2 = step_2 >> 1U;
        }
        float next_1 = group_uniform_float_0((*kernelContext_80->g_il_best_0)[int(0)], i_5);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!(next_1 > end_1))
        {
            break;
        }
        uint _S514 = r_19 + 1U;
        end_1 = next_1;
        r_19 = _S514;
    }
    if(i_5 == 0U)
    {
        atomic_store_explicit(kernelContext_80->atom_0+_S510, (as_type<uint>((end_1))), memory_order_relaxed);
        if(r_19 > rounds_1)
        {
            uint _S515 = a_counters_1(kernelContext_80);
            uint _S516 = atomic_fetch_or_explicit(kernelContext_80->atom_0+(_S515 + 3U), 256U, memory_order_relaxed);
        }
    }
    return;
}

void il_tube_collect_1(uint k_20, KernelContext_0 thread* kernelContext_81)
{
    thread uint b_30;
    thread float2 t_5;
    bool _S517 = il_tube_1(k_20, &b_30, &t_5, kernelContext_81);
    if(!_S517)
    {
        return;
    }
    uint _S518 = w_il_tube_0(kernelContext_81);
    uint _S519 = a_il_0(b_30, kernelContext_81);
    uint _S520 = atomic_load_explicit(kernelContext_81->atom_0+(_S519 + 4U), memory_order_relaxed);
    uint _S521 = a_il_0(b_30, kernelContext_81);
    uint _S522 = atomic_fetch_add_explicit(kernelContext_81->atom_0+(_S521 + 5U), 1U, memory_order_relaxed);
    uint at_7 = _S518 + 2U * (_S520 + _S522);
    *(kernelContext_81->work_0+at_7) = (as_type<uint>((t_5.x)));
    *(kernelContext_81->work_0+(at_7 + 1U)) = (as_type<uint>((t_5.y)));
    return;
}

void il_tube_base_1(uint b_31, KernelContext_0 thread* kernelContext_82)
{
    bool _S523;
    if(b_31 < (kernelContext_82->params_0->body_count_0))
    {
        bool _S524 = il_struck_1(b_31, kernelContext_82);
        _S523 = _S524;
    }
    else
    {
        _S523 = false;
    }
    if(_S523)
    {
        uint _S525 = a_il_0(b_31, kernelContext_82);
        atomic<uint> device* _S526 = kernelContext_82->atom_0+(_S525 + 4U);
        uint _S527 = a_il_cursor_1(kernelContext_82);
        atomic<uint> device* _S528 = kernelContext_82->atom_0+_S527;
        uint _S529 = atomic_load_explicit(kernelContext_82->atom_0+(_S525 + 1U), memory_order_relaxed);
        uint _S530 = atomic_fetch_add_explicit(_S528, _S529, memory_order_relaxed);
        atomic_store_explicit(_S526, _S530, memory_order_relaxed);
    }
    return;
}

void il_tube_count_1(uint k_21, KernelContext_0 thread* kernelContext_83)
{
    thread uint b_32;
    thread float2 t_6;
    bool _S531 = il_tube_1(k_21, &b_32, &t_6, kernelContext_83);
    if(_S531)
    {
        uint _S532 = a_il_0(b_32, kernelContext_83);
        uint _S533 = atomic_fetch_add_explicit(kernelContext_83->atom_0+(_S532 + 1U), 1U, memory_order_relaxed);
    }
    return;
}

uint a_first_1(uint shot_3, KernelContext_0 thread* kernelContext_84)
{
    uint _S534 = a_strike_0(kernelContext_84);
    return _S534 + 29U * kernelContext_84->params_0->body_count_0 + shot_3;
}

void il_begin_1(uint b_33, KernelContext_0 thread* kernelContext_85)
{
    bool _S535;
    if(b_33 >= (kernelContext_85->params_0->body_count_0))
    {
        _S535 = true;
    }
    else
    {
        bool _S536 = il_struck_1(b_33, kernelContext_85);
        _S535 = !_S536;
    }
    if(_S535)
    {
        return;
    }
    thread uint shot_4;
    bool _S537 = struck_0(b_33, &shot_4, kernelContext_85);
    uint _S538 = a_strike_0(kernelContext_85);
    uint _S539 = atomic_load_explicit(kernelContext_85->atom_0+(_S538 + 9U * b_33 + 6U), memory_order_relaxed);
    uint _S540 = a_first_1(shot_4, kernelContext_85);
    uint _S541 = atomic_load_explicit(kernelContext_85->atom_0+_S540, memory_order_relaxed);
    if(_S539 != _S541)
    {
        uint _S542 = strike_at_0(b_33, kernelContext_85);
        (*(kernelContext_85->frames_0+_S542))[int(3)] = 0.0f;
        return;
    }
    thread float3 contact_16;
    thread float3 d_18;
    thread float speed_13;
    il_path_1(b_33, &contact_16, &d_18, &speed_13, kernelContext_85);
    uint _S543 = il_entry_1(b_33, kernelContext_85);
    IlStriker_0 _S544 = il_striker_1(b_33, kernelContext_85);
    float2 _S545 = il_interval_0(_S543, contact_16, d_18, _S544.radius_0, kernelContext_85);
    uint _S546 = a_il_0(b_33, kernelContext_85);
    atomic_store_explicit(kernelContext_85->atom_0+_S546, (as_type<uint>((max(_S545.y, 0.0f)))), memory_order_relaxed);
    uint i_6 = 1U;
    for(;;)
    {
        if(i_6 < 6U)
        {
        }
        else
        {
            break;
        }
        atomic_store_explicit(kernelContext_85->atom_0+(_S546 + i_6), 0U, memory_order_relaxed);
        i_6 = i_6 + 1U;
    }
    return;
}

[[kernel]] void fr_events_reset(uint3 id_0 [[thread_position_in_grid]], FractureParams_0 constant* params_1 [[buffer(0)]], atomic<uint> device* atom_1 [[buffer(5)]], uint device* work_1 [[buffer(4)]], uint device* sort_1 [[buffer(11)]], packed_float4 device* loads_1 [[buffer(12)]], packed_float4 device* frames_1 [[buffer(6)]], packed_float4 device* bodies_1 [[buffer(7)]], packed_float4 device* chunks_1 [[buffer(1)]], Record_natural_0 device* manifolds_1 [[buffer(10)]], packed_uint4 device* bonds_1 [[buffer(2)]], uint device* args_1 [[buffer(13)]], uint device* info_1 [[buffer(15)]], ScanParams_0 constant* scan_1 [[buffer(14)]], packed_float4 device* parts_1 [[buffer(3)]], packed_float4 device* colliders_1 [[buffer(8)]], packed_uint4 device* collider_info_1 [[buffer(9)]], packed_float4 device* view_chunks_1 [[buffer(17)]], ViewParams_0 constant* view_1 [[buffer(16)]], packed_float4 device* objects_1 [[buffer(18)]], uint device* shot_bodies_1 [[buffer(20)]], float device* lines_1 [[buffer(19)]], packed_float4 device* geometry_1 [[buffer(21)]], packed_float4 device* shots_1 [[buffer(22)]], packed_float4 device* lp_1 [[buffer(24)]], packed_float4 device* ext_2 [[buffer(23)]], packed_float4 device* engine_contacts_1 [[buffer(25)]], CrushParams_0 constant* crush_1 [[buffer(28)]], packed_float4 device* crush_rw_1 [[buffer(27)]], packed_float4 device* crush_tab_1 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_86;
    (&kernelContext_86)->params_0 = params_1;
    (&kernelContext_86)->atom_0 = atom_1;
    (&kernelContext_86)->work_0 = work_1;
    (&kernelContext_86)->sort_0 = sort_1;
    (&kernelContext_86)->loads_0 = loads_1;
    (&kernelContext_86)->frames_0 = frames_1;
    (&kernelContext_86)->bodies_0 = bodies_1;
    (&kernelContext_86)->chunks_0 = chunks_1;
    (&kernelContext_86)->manifolds_0 = manifolds_1;
    (&kernelContext_86)->bonds_0 = bonds_1;
    (&kernelContext_86)->args_0 = args_1;
    (&kernelContext_86)->info_0 = info_1;
    (&kernelContext_86)->scan_0 = scan_1;
    (&kernelContext_86)->parts_0 = parts_1;
    (&kernelContext_86)->colliders_0 = colliders_1;
    (&kernelContext_86)->collider_info_0 = collider_info_1;
    (&kernelContext_86)->view_chunks_0 = view_chunks_1;
    (&kernelContext_86)->view_0 = view_1;
    (&kernelContext_86)->objects_0 = objects_1;
    (&kernelContext_86)->shot_bodies_0 = shot_bodies_1;
    (&kernelContext_86)->lines_0 = lines_1;
    (&kernelContext_86)->geometry_0 = geometry_1;
    (&kernelContext_86)->shots_0 = shots_1;
    (&kernelContext_86)->lp_0 = lp_1;
    (&kernelContext_86)->ext_0 = ext_2;
    (&kernelContext_86)->engine_contacts_0 = engine_contacts_1;
    (&kernelContext_86)->crush_0 = crush_1;
    (&kernelContext_86)->crush_rw_0 = crush_rw_1;
    (&kernelContext_86)->crush_tab_0 = crush_tab_1;
    threadgroup array<uint, int(1024)> g_scan_1;
    (&kernelContext_86)->g_scan_0 = &g_scan_1;
    threadgroup array<float, int(64)> g_il_best_1;
    (&kernelContext_86)->g_il_best_0 = &g_il_best_1;
    threadgroup array<float, int(256)> g_gi_x_1;
    (&kernelContext_86)->g_gi_x_0 = &g_gi_x_1;
    threadgroup array<float, int(256)> g_gi_m_1;
    (&kernelContext_86)->g_gi_m_0 = &g_gi_m_1;
    threadgroup array<uint, int(1280)> g_gi_lo_1;
    (&kernelContext_86)->g_gi_lo_0 = &g_gi_lo_1;
    threadgroup array<uint, int(1280)> g_gi_hi_1;
    (&kernelContext_86)->g_gi_hi_0 = &g_gi_hi_1;
    uint _S547 = a_counters_1(&kernelContext_86);
    atomic_store_explicit((&kernelContext_86)->atom_0+(_S547 + 20U), 0U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_86)->atom_0+(_S547 + 21U), 0U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_86)->atom_0+(_S547 + 22U), 0U, memory_order_relaxed);
    return;
}

bool live_0(uint c_6, KernelContext_0 thread* kernelContext_87)
{
    bool _S548;
    if(c_6 < (kernelContext_87->params_0->chunk_used_0))
    {
        uint _S549 = body_of_0(c_6, kernelContext_87);
        _S548 = _S549 != 4294967295U;
    }
    else
    {
        _S548 = false;
    }
    return _S548;
}

uint w_cs_rows_1(KernelContext_0 thread* kernelContext_88)
{
    uint _S550 = w_host_breaks_0(kernelContext_88);
    return _S550 + 1U + kernelContext_88->params_0->bond_count_0;
}

uint w_frame_0(KernelContext_0 thread* kernelContext_89)
{
    uint _S551 = w_cs_rows_1(kernelContext_89);
    return _S551 + 1U;
}

uint frame_parity_0(KernelContext_0 thread* kernelContext_90)
{
    uint _S552 = w_frame_0(kernelContext_90);
    return *(kernelContext_90->work_0+_S552);
}

uint l_vec_0(KernelContext_0 thread* kernelContext_91)
{
    return kernelContext_91->params_0->chunk_count_0 + 6U * kernelContext_91->params_0->pool_cap_0;
}

float3 rotate_1(const Quat_0 thread* q_11, float3 v_10)
{
    float3 qv_1 = float3(q_11->x_0, q_11->y_0, q_11->z_0);
    float3 t_7 = cross(qv_1, v_10) * float3(2.0f) ;
    return v_10 + t_7 * float3(q_11->w_0)  + cross(qv_1, t_7);
}

uint l_pool_0(uint half_1, KernelContext_0 thread* kernelContext_92)
{
    return kernelContext_92->params_0->chunk_count_0 + 3U * kernelContext_92->params_0->pool_cap_0 * half_1;
}

float pulse_mean_0(float start_0, float plateau_0, float plateau_time_0, float peak_0, float duration_0, float dt_1)
{
    float _S553 = start_0 + plateau_time_0;
    float sum_0 = plateau_0 * max(min(_S553, dt_1) - max(start_0, 0.0f), 0.0f);
    float _S554 = max(0.0f, _S553);
    float _S555 = min(dt_1, _S553 + duration_0);
    bool _S556;
    if(_S555 > _S554)
    {
        _S556 = duration_0 > 0.0f;
    }
    else
    {
        _S556 = false;
    }
    float sum_1;
    if(_S556)
    {
        float w_2 = 3.14159274101257324f / duration_0;
        sum_1 = sum_0 + peak_0 / w_2 * (cos(w_2 * (_S554 - _S553)) - cos(w_2 * (_S555 - _S553)));
    }
    else
    {
        sum_1 = sum_0;
    }
    return sum_1 / dt_1;
}

float hertz_duration_0(float m_0, float r_20, float e_2, float v_11)
{
    return 2.86999988555908203f * pow(m_0 * m_0 / (r_20 * e_2 * e_2 * max(abs(v_11), 0.00100000004749745f)), 0.20000000298023224f);
}

[[kernel]] void fr_loads(uint3 id_1 [[thread_position_in_grid]], FractureParams_0 constant* params_2 [[buffer(0)]], atomic<uint> device* atom_2 [[buffer(5)]], uint device* work_2 [[buffer(4)]], uint device* sort_2 [[buffer(11)]], packed_float4 device* loads_2 [[buffer(12)]], packed_float4 device* frames_2 [[buffer(6)]], packed_float4 device* bodies_2 [[buffer(7)]], packed_float4 device* chunks_2 [[buffer(1)]], Record_natural_0 device* manifolds_2 [[buffer(10)]], packed_uint4 device* bonds_2 [[buffer(2)]], uint device* args_2 [[buffer(13)]], uint device* info_2 [[buffer(15)]], ScanParams_0 constant* scan_2 [[buffer(14)]], packed_float4 device* parts_2 [[buffer(3)]], packed_float4 device* colliders_2 [[buffer(8)]], packed_uint4 device* collider_info_2 [[buffer(9)]], packed_float4 device* view_chunks_2 [[buffer(17)]], ViewParams_0 constant* view_2 [[buffer(16)]], packed_float4 device* objects_2 [[buffer(18)]], uint device* shot_bodies_2 [[buffer(20)]], float device* lines_2 [[buffer(19)]], packed_float4 device* geometry_2 [[buffer(21)]], packed_float4 device* shots_2 [[buffer(22)]], packed_float4 device* lp_2 [[buffer(24)]], packed_float4 device* ext_3 [[buffer(23)]], packed_float4 device* engine_contacts_2 [[buffer(25)]], CrushParams_0 constant* crush_2 [[buffer(28)]], packed_float4 device* crush_rw_2 [[buffer(27)]], packed_float4 device* crush_tab_2 [[buffer(26)]])
{
    float3 f_total_0;
    float3 t_total_0;
    bool overflow_0;
    bool overflow_1;
    float m_1;
    uint p_10;
    uint kept_0;
    uint q3_0;
    float3 f_total_1;
    float3 t_total_1;
    thread KernelContext_0 kernelContext_93;
    (&kernelContext_93)->params_0 = params_2;
    (&kernelContext_93)->atom_0 = atom_2;
    (&kernelContext_93)->work_0 = work_2;
    (&kernelContext_93)->sort_0 = sort_2;
    (&kernelContext_93)->loads_0 = loads_2;
    (&kernelContext_93)->frames_0 = frames_2;
    (&kernelContext_93)->bodies_0 = bodies_2;
    (&kernelContext_93)->chunks_0 = chunks_2;
    (&kernelContext_93)->manifolds_0 = manifolds_2;
    (&kernelContext_93)->bonds_0 = bonds_2;
    (&kernelContext_93)->args_0 = args_2;
    (&kernelContext_93)->info_0 = info_2;
    (&kernelContext_93)->scan_0 = scan_2;
    (&kernelContext_93)->parts_0 = parts_2;
    (&kernelContext_93)->colliders_0 = colliders_2;
    (&kernelContext_93)->collider_info_0 = collider_info_2;
    (&kernelContext_93)->view_chunks_0 = view_chunks_2;
    (&kernelContext_93)->view_0 = view_2;
    (&kernelContext_93)->objects_0 = objects_2;
    (&kernelContext_93)->shot_bodies_0 = shot_bodies_2;
    (&kernelContext_93)->lines_0 = lines_2;
    (&kernelContext_93)->geometry_0 = geometry_2;
    (&kernelContext_93)->shots_0 = shots_2;
    (&kernelContext_93)->lp_0 = lp_2;
    (&kernelContext_93)->ext_0 = ext_3;
    (&kernelContext_93)->engine_contacts_0 = engine_contacts_2;
    (&kernelContext_93)->crush_0 = crush_2;
    (&kernelContext_93)->crush_rw_0 = crush_rw_2;
    (&kernelContext_93)->crush_tab_0 = crush_tab_2;
    threadgroup array<uint, int(1024)> g_scan_2;
    (&kernelContext_93)->g_scan_0 = &g_scan_2;
    threadgroup array<float, int(64)> g_il_best_2;
    (&kernelContext_93)->g_il_best_0 = &g_il_best_2;
    threadgroup array<float, int(256)> g_gi_x_2;
    (&kernelContext_93)->g_gi_x_0 = &g_gi_x_2;
    threadgroup array<float, int(256)> g_gi_m_2;
    (&kernelContext_93)->g_gi_m_0 = &g_gi_m_2;
    threadgroup array<uint, int(1280)> g_gi_lo_2;
    (&kernelContext_93)->g_gi_lo_0 = &g_gi_lo_2;
    threadgroup array<uint, int(1280)> g_gi_hi_2;
    (&kernelContext_93)->g_gi_hi_0 = &g_gi_hi_2;
    uint k_22 = id_1.x;
    bool _S557 = live_0(k_22, &kernelContext_93);
    if(!_S557)
    {
        return;
    }
    uint _S558 = frame_parity_0(&kernelContext_93);
    uint to_0 = 1U - _S558;
    uint _S559 = w_pulses_0(&kernelContext_93);
    uint _S560 = 4U * k_22;
    uint _S561 = _S559 + _S560;
    uint _S562 = _S561 + 2U * _S558;
    uint off_0 = *((&kernelContext_93)->work_0+_S562);
    uint device* _S563 = (&kernelContext_93)->work_0+(_S562 + 1U);
    uint carried_0 = *_S563;
    uint mcount_0 = (&kernelContext_93)->sort_0[(&kernelContext_93)->params_0->chunk_count_0 + 1U + k_22];
    bool first_0;
    if((*_S563) == 0U)
    {
        first_0 = mcount_0 == 0U;
    }
    else
    {
        first_0 = false;
    }
    if(first_0)
    {
        uint _S564 = _S561 + 2U * to_0;
        *((&kernelContext_93)->work_0+_S564) = 0U;
        *((&kernelContext_93)->work_0+(_S564 + 1U)) = 0U;
        packed_float4 _S565 = packed_float4(float4(0.0f) ) ;
        *((&kernelContext_93)->loads_0+k_22) = _S565;
        if(((&kernelContext_93)->params_0->load_model_0) == 1U)
        {
            uint _S566 = l_vec_0(&kernelContext_93);
            uint _S567 = _S566 + 2U * k_22;
            *((&kernelContext_93)->loads_0+_S567) = _S565;
            *((&kernelContext_93)->loads_0+(_S567 + 1U)) = _S565;
        }
        return;
    }
    uint _S568 = body_of_0(k_22, &kernelContext_93);
    uint b_34 = 7U * _S568;
    thread Quat_0 q_12;
    thread float3 origin_3;
    structure_pose_0(_S568, b_34, &q_12, &origin_3, &kernelContext_93);
    float4 _S569 = float4(*((&kernelContext_93)->chunks_0+_S560)) ;
    float3 _S570 = _S569.xyz;
    thread Quat_0 _S571 = q_12;
    float3 _S572 = rotate_0(&_S571, _S570);
    float3 centre_0 = origin_3 + _S572;
    float inv_mass_2 = (float4(*((&kernelContext_93)->bodies_0+b_34)) ).w;
    float m_body_0;
    if(inv_mass_2 > 0.0f)
    {
        m_body_0 = 1.0f / inv_mass_2;
    }
    else
    {
        m_body_0 = float_bits_0(2139095040U);
    }
    uint room_0 = carried_0 + mcount_0;
    uint base_0;
    uint room_1;
    if(room_0 != 0U)
    {
        uint _S573 = a_counters_1(&kernelContext_93);
        uint base_1 = atomic_fetch_add_explicit((&kernelContext_93)->atom_0+(_S573 + 5U + to_0), room_0, memory_order_relaxed);
        if((base_1 + room_0) > ((&kernelContext_93)->params_0->pool_cap_0))
        {
            uint _S574 = atomic_fetch_or_explicit((&kernelContext_93)->atom_0+(_S573 + 3U), 8U, memory_order_relaxed);
            if(base_1 < ((&kernelContext_93)->params_0->pool_cap_0))
            {
                base_0 = (&kernelContext_93)->params_0->pool_cap_0 - base_1;
            }
            else
            {
                base_0 = 0U;
            }
        }
        else
        {
            base_0 = room_0;
        }
        uint _S575 = base_0;
        base_0 = base_1;
        room_1 = _S575;
    }
    else
    {
        base_0 = 0U;
        room_1 = room_0;
    }
    uint _S576 = (&kernelContext_93)->params_0->chunk_count_0;
    float _S577 = _S569.w;
    float4 _S578 = float4(*((&kernelContext_93)->chunks_0+(_S560 + 3U))) ;
    float _S579 = (&kernelContext_93)->params_0->band_0;
    float _S580 = (&kernelContext_93)->params_0->dt_0;
    bool _S581 = ((&kernelContext_93)->params_0->impact_peak_0) != 0U;
    uint _S582 = l_pool_0(_S558, &kernelContext_93);
    uint _S583 = _S582 + 3U * off_0;
    uint _S584 = l_pool_0(to_0, &kernelContext_93);
    uint _S585 = _S584 + 3U * base_0;
    for(;;)
    {
        float3 _S586 = float3(0.0f) ;
        uint _S587 = (&kernelContext_93)->sort_0[k_22];
        uint _S588 = (&kernelContext_93)->sort_0[_S576 + 1U + k_22];
        first_0 = true;
        uint last_0 = 0U;
        uint step_3 = 0U;
        f_total_0 = _S586;
        t_total_0 = _S586;
        for(;;)
        {
            if(step_3 < _S588)
            {
            }
            else
            {
                break;
            }
            p_10 = 4294967295U;
            kept_0 = 0U;
            q3_0 = 0U;
            for(;;)
            {
                if(q3_0 < _S588)
                {
                }
                else
                {
                    break;
                }
                uint key_1 = (uint4((&kernelContext_93)->manifolds_0[_S587 + q3_0].ids_0) ).y + 1U;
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
                    if(p_10 == 4294967295U)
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
                    p_10 = q3_0;
                    kept_0 = key_1;
                }
                q3_0 = q3_0 + 1U;
            }
            if(p_10 == 4294967295U)
            {
                break;
            }
            Record_natural_0 r_21 = (&kernelContext_93)->manifolds_0[_S587 + p_10];
            float4 _S589 = float4(r_21.impulse_0) ;
            float3 _S590 = _S589.xyz;
            float j_4 = length(_S590);
            if(j_4 == 0.0f)
            {
                uint _S591 = step_3 + 1U;
                first_0 = false;
                last_0 = kept_0;
                step_3 = _S591;
                continue;
            }
            float m_other_0 = (float4(r_21.other_0) ).x;
            if(isinf(m_body_0))
            {
                if(isinf(m_other_0))
                {
                    m_1 = _S577;
                }
                else
                {
                    m_1 = m_other_0;
                }
            }
            else
            {
                if(isinf(m_other_0))
                {
                    m_1 = m_body_0;
                }
                else
                {
                    m_1 = m_body_0 * m_other_0 / (m_body_0 + m_other_0);
                }
            }
            float _S592 = min(j_4, 2.0f * m_1 * max(_S589.w - _S579, 0.0f));
            if(_S592 < j_4)
            {
                float3 f_1 = _S590 / float3(j_4)  * float3(((j_4 - _S592) / _S580)) ;
                float3 _S593 = t_total_0 + cross((float4(r_21.point_0) ).xyz - centre_0, f_1);
                f_total_1 = f_total_0 + f_1;
                t_total_1 = _S593;
            }
            else
            {
                f_total_1 = f_total_0;
                t_total_1 = t_total_0;
            }
            f_total_0 = f_total_1;
            t_total_0 = t_total_1;
            uint _S591 = step_3 + 1U;
            first_0 = false;
            last_0 = kept_0;
            step_3 = _S591;
        }
        p_10 = 0U;
        kept_0 = 0U;
        for(;;)
        {
            if(p_10 < carried_0)
            {
            }
            else
            {
                break;
            }
            uint _S594 = _S583 + 3U * p_10;
            float4 _S595 = float4(*((&kernelContext_93)->loads_0+_S594)) ;
            thread float4 a_5 = _S595;
            float4 _S596 = float4(*((&kernelContext_93)->loads_0+(_S594 + 1U))) ;
            float4 _S597 = float4(*((&kernelContext_93)->loads_0+(_S594 + 2U))) ;
            float _S598 = _S596.w;
            float mean_0 = pulse_mean_0(_S595.x, _S595.y, _S595.z, _S595.w, _S598, _S580);
            if(mean_0 != 0.0f)
            {
                float3 f_2 = _S597.xyz * float3(mean_0) ;
                float3 _S599 = t_total_0 + cross(_S596.xyz - centre_0, f_2);
                f_total_0 = f_total_0 + f_2;
                t_total_0 = _S599;
            }
            if((a_5.x + a_5.z + _S598) > _S580)
            {
                a_5.x = a_5.x - _S580;
                uint _S600 = _S585 + 3U * kept_0;
                *((&kernelContext_93)->loads_0+_S600) = packed_float4(a_5) ;
                *((&kernelContext_93)->loads_0+(_S600 + 1U)) = packed_float4(_S596) ;
                *((&kernelContext_93)->loads_0+(_S600 + 2U)) = packed_float4(_S597) ;
                kept_0 = kept_0 + 1U;
            }
            p_10 = p_10 + 1U;
        }
        q3_0 = 0U;
        overflow_0 = false;
        for(;;)
        {
            if(q3_0 < _S588)
            {
            }
            else
            {
                break;
            }
            Record_natural_0 r_22 = (&kernelContext_93)->manifolds_0[_S587 + q3_0];
            float4 _S601 = float4(r_22.impulse_0) ;
            float3 _S602 = _S601.xyz;
            float j_5 = length(_S602);
            if(j_5 == 0.0f)
            {
                overflow_1 = overflow_0;
                q3_0 = q3_0 + 1U;
                overflow_0 = overflow_1;
                continue;
            }
            float4 _S603 = float4(r_22.other_0) ;
            float m_other_1 = _S603.x;
            if(isinf(m_body_0))
            {
                if(isinf(m_other_1))
                {
                    m_1 = _S577;
                }
                else
                {
                    m_1 = m_other_1;
                }
            }
            else
            {
                if(isinf(m_other_1))
                {
                    m_1 = m_body_0;
                }
                else
                {
                    m_1 = m_body_0 * m_other_1 / (m_body_0 + m_other_1);
                }
            }
            float _S604 = _S601.w;
            float _S605 = min(j_5, 2.0f * m_1 * max(_S604 - _S579, 0.0f));
            if(_S605 <= 0.0f)
            {
                overflow_1 = overflow_0;
                q3_0 = q3_0 + 1U;
                overflow_0 = overflow_1;
                continue;
            }
            float _S606 = _S578.y;
            float duration_1 = hertz_duration_0(m_1, min(_S603.z, _S578.z), 1.0f / ((1.0f - _S606 * _S606) / _S578.x + 1.0f / _S603.y), _S604);
            float peak_1 = 3.14159274101257324f * _S605 / (2.0f * duration_1);
            float3 dir_0 = _S602 / float3(j_5) ;
            float mean_1;
            if(_S581)
            {
                mean_1 = peak_1;
            }
            else
            {
                mean_1 = pulse_mean_0(0.0f, 0.0f, 0.0f, peak_1, duration_1, _S580);
            }
            if(mean_1 != 0.0f)
            {
                float3 f_3 = dir_0 * float3(mean_1) ;
                float3 _S607 = t_total_0 + cross((float4(r_22.point_0) ).xyz - centre_0, f_3);
                f_total_1 = f_total_0 + f_3;
                t_total_1 = _S607;
            }
            else
            {
                f_total_1 = f_total_0;
                t_total_1 = t_total_0;
            }
            uint kept_1;
            if(duration_1 > _S580)
            {
                if(kept_0 < room_1)
                {
                    uint _S608 = _S585 + 3U * kept_0;
                    *((&kernelContext_93)->loads_0+_S608) = packed_float4(float4(- _S580, 0.0f, 0.0f, peak_1)) ;
                    *((&kernelContext_93)->loads_0+(_S608 + 1U)) = packed_float4(float4((float4(r_22.point_0) ).xyz, duration_1)) ;
                    *((&kernelContext_93)->loads_0+(_S608 + 2U)) = packed_float4(float4(dir_0, 0.0f)) ;
                    kept_1 = kept_0 + 1U;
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
            q3_0 = q3_0 + 1U;
            overflow_0 = overflow_1;
        }
        break;
    }
    if(overflow_0)
    {
        uint _S609 = a_counters_1(&kernelContext_93);
        uint _S610 = atomic_fetch_or_explicit((&kernelContext_93)->atom_0+(_S609 + 3U), 8U, memory_order_relaxed);
    }
    uint _S611 = _S561 + 2U * to_0;
    *((&kernelContext_93)->work_0+_S611) = base_0;
    *((&kernelContext_93)->work_0+(_S611 + 1U)) = kept_0;
    *((&kernelContext_93)->loads_0+k_22) = packed_float4(float4(length(f_total_0), f_total_0)) ;
    if(((&kernelContext_93)->params_0->load_model_0) == 1U)
    {
        uint _S612 = l_vec_0(&kernelContext_93);
        uint _S613 = _S612 + 2U * k_22;
        *((&kernelContext_93)->loads_0+_S613) = packed_float4(float4(f_total_0, 0.0f)) ;
        *((&kernelContext_93)->loads_0+(_S613 + 1U)) = packed_float4(float4(t_total_0, 0.0f)) ;
    }
    return;
}

[[kernel]] void fr_breaks(uint3 id_2 [[thread_position_in_grid]], FractureParams_0 constant* params_3 [[buffer(0)]], atomic<uint> device* atom_3 [[buffer(5)]], uint device* work_3 [[buffer(4)]], uint device* sort_3 [[buffer(11)]], packed_float4 device* loads_3 [[buffer(12)]], packed_float4 device* frames_3 [[buffer(6)]], packed_float4 device* bodies_3 [[buffer(7)]], packed_float4 device* chunks_3 [[buffer(1)]], Record_natural_0 device* manifolds_3 [[buffer(10)]], packed_uint4 device* bonds_3 [[buffer(2)]], uint device* args_3 [[buffer(13)]], uint device* info_3 [[buffer(15)]], ScanParams_0 constant* scan_3 [[buffer(14)]], packed_float4 device* parts_3 [[buffer(3)]], packed_float4 device* colliders_3 [[buffer(8)]], packed_uint4 device* collider_info_3 [[buffer(9)]], packed_float4 device* view_chunks_3 [[buffer(17)]], ViewParams_0 constant* view_3 [[buffer(16)]], packed_float4 device* objects_3 [[buffer(18)]], uint device* shot_bodies_3 [[buffer(20)]], float device* lines_3 [[buffer(19)]], packed_float4 device* geometry_3 [[buffer(21)]], packed_float4 device* shots_3 [[buffer(22)]], packed_float4 device* lp_3 [[buffer(24)]], packed_float4 device* ext_4 [[buffer(23)]], packed_float4 device* engine_contacts_3 [[buffer(25)]], CrushParams_0 constant* crush_3 [[buffer(28)]], packed_float4 device* crush_rw_3 [[buffer(27)]], packed_float4 device* crush_tab_3 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_94;
    (&kernelContext_94)->params_0 = params_3;
    (&kernelContext_94)->atom_0 = atom_3;
    (&kernelContext_94)->work_0 = work_3;
    (&kernelContext_94)->sort_0 = sort_3;
    (&kernelContext_94)->loads_0 = loads_3;
    (&kernelContext_94)->frames_0 = frames_3;
    (&kernelContext_94)->bodies_0 = bodies_3;
    (&kernelContext_94)->chunks_0 = chunks_3;
    (&kernelContext_94)->manifolds_0 = manifolds_3;
    (&kernelContext_94)->bonds_0 = bonds_3;
    (&kernelContext_94)->args_0 = args_3;
    (&kernelContext_94)->info_0 = info_3;
    (&kernelContext_94)->scan_0 = scan_3;
    (&kernelContext_94)->parts_0 = parts_3;
    (&kernelContext_94)->colliders_0 = colliders_3;
    (&kernelContext_94)->collider_info_0 = collider_info_3;
    (&kernelContext_94)->view_chunks_0 = view_chunks_3;
    (&kernelContext_94)->view_0 = view_3;
    (&kernelContext_94)->objects_0 = objects_3;
    (&kernelContext_94)->shot_bodies_0 = shot_bodies_3;
    (&kernelContext_94)->lines_0 = lines_3;
    (&kernelContext_94)->geometry_0 = geometry_3;
    (&kernelContext_94)->shots_0 = shots_3;
    (&kernelContext_94)->lp_0 = lp_3;
    (&kernelContext_94)->ext_0 = ext_4;
    (&kernelContext_94)->engine_contacts_0 = engine_contacts_3;
    (&kernelContext_94)->crush_0 = crush_3;
    (&kernelContext_94)->crush_rw_0 = crush_rw_3;
    (&kernelContext_94)->crush_tab_0 = crush_tab_3;
    threadgroup array<uint, int(1024)> g_scan_3;
    (&kernelContext_94)->g_scan_0 = &g_scan_3;
    threadgroup array<float, int(64)> g_il_best_3;
    (&kernelContext_94)->g_il_best_0 = &g_il_best_3;
    threadgroup array<float, int(256)> g_gi_x_3;
    (&kernelContext_94)->g_gi_x_0 = &g_gi_x_3;
    threadgroup array<float, int(256)> g_gi_m_3;
    (&kernelContext_94)->g_gi_m_0 = &g_gi_m_3;
    threadgroup array<uint, int(1280)> g_gi_lo_3;
    (&kernelContext_94)->g_gi_lo_0 = &g_gi_lo_3;
    threadgroup array<uint, int(1280)> g_gi_hi_3;
    (&kernelContext_94)->g_gi_hi_0 = &g_gi_hi_3;
    uint i_7 = id_2.x;
    bool _S614;
    if(i_7 >= (params_3->bond_used_0))
    {
        _S614 = true;
    }
    else
    {
        uint _S615 = w_alive_0(&kernelContext_94);
        _S614 = (*((&kernelContext_94)->work_0+(_S615 + i_7))) == 0U;
    }
    if(_S614)
    {
        return;
    }
    uint4 _S616 = uint4(*((&kernelContext_94)->bonds_0+i_7)) ;
    uint _S617 = _S616.x;
    if((max((float4(*((&kernelContext_94)->loads_0+_S617)) ).x, (float4(*((&kernelContext_94)->loads_0+_S616.y)) ).x)) > (as_type<float>((_S616.z))))
    {
        uint _S618 = w_alive_0(&kernelContext_94);
        *((&kernelContext_94)->work_0+(_S618 + i_7)) = 0U;
        uint _S619 = a_dirty_0(&kernelContext_94);
        uint _S620 = body_of_0(_S617, &kernelContext_94);
        uint _S621 = atomic_fetch_or_explicit((&kernelContext_94)->atom_0+(_S619 + _S620), 1U, memory_order_relaxed);
        uint _S622 = a_counters_1(&kernelContext_94);
        uint _S623 = atomic_fetch_add_explicit((&kernelContext_94)->atom_0+_S622, 1U, memory_order_relaxed);
        uint _S624 = atomic_fetch_add_explicit((&kernelContext_94)->atom_0+(_S622 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_7, &kernelContext_94);
    }
    return;
}

uint a_moved_0(KernelContext_0 thread* kernelContext_95)
{
    uint _S625 = a_events_0(kernelContext_95);
    return _S625 + kernelContext_95->params_0->ev_broken_cap_0;
}

uint a_view_0(KernelContext_0 thread* kernelContext_96)
{
    uint _S626 = a_moved_0(kernelContext_96);
    return _S626 + 2U * kernelContext_96->params_0->ev_moved_cap_0;
}

[[kernel]] void fr_stress_clear(uint3 id_3 [[thread_position_in_grid]], FractureParams_0 constant* params_4 [[buffer(0)]], atomic<uint> device* atom_4 [[buffer(5)]], uint device* work_4 [[buffer(4)]], uint device* sort_4 [[buffer(11)]], packed_float4 device* loads_4 [[buffer(12)]], packed_float4 device* frames_4 [[buffer(6)]], packed_float4 device* bodies_4 [[buffer(7)]], packed_float4 device* chunks_4 [[buffer(1)]], Record_natural_0 device* manifolds_4 [[buffer(10)]], packed_uint4 device* bonds_4 [[buffer(2)]], uint device* args_4 [[buffer(13)]], uint device* info_4 [[buffer(15)]], ScanParams_0 constant* scan_4 [[buffer(14)]], packed_float4 device* parts_4 [[buffer(3)]], packed_float4 device* colliders_4 [[buffer(8)]], packed_uint4 device* collider_info_4 [[buffer(9)]], packed_float4 device* view_chunks_4 [[buffer(17)]], ViewParams_0 constant* view_4 [[buffer(16)]], packed_float4 device* objects_4 [[buffer(18)]], uint device* shot_bodies_4 [[buffer(20)]], float device* lines_4 [[buffer(19)]], packed_float4 device* geometry_4 [[buffer(21)]], packed_float4 device* shots_4 [[buffer(22)]], packed_float4 device* lp_4 [[buffer(24)]], packed_float4 device* ext_5 [[buffer(23)]], packed_float4 device* engine_contacts_4 [[buffer(25)]], CrushParams_0 constant* crush_4 [[buffer(28)]], packed_float4 device* crush_rw_4 [[buffer(27)]], packed_float4 device* crush_tab_4 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_97;
    (&kernelContext_97)->params_0 = params_4;
    (&kernelContext_97)->atom_0 = atom_4;
    (&kernelContext_97)->work_0 = work_4;
    (&kernelContext_97)->sort_0 = sort_4;
    (&kernelContext_97)->loads_0 = loads_4;
    (&kernelContext_97)->frames_0 = frames_4;
    (&kernelContext_97)->bodies_0 = bodies_4;
    (&kernelContext_97)->chunks_0 = chunks_4;
    (&kernelContext_97)->manifolds_0 = manifolds_4;
    (&kernelContext_97)->bonds_0 = bonds_4;
    (&kernelContext_97)->args_0 = args_4;
    (&kernelContext_97)->info_0 = info_4;
    (&kernelContext_97)->scan_0 = scan_4;
    (&kernelContext_97)->parts_0 = parts_4;
    (&kernelContext_97)->colliders_0 = colliders_4;
    (&kernelContext_97)->collider_info_0 = collider_info_4;
    (&kernelContext_97)->view_chunks_0 = view_chunks_4;
    (&kernelContext_97)->view_0 = view_4;
    (&kernelContext_97)->objects_0 = objects_4;
    (&kernelContext_97)->shot_bodies_0 = shot_bodies_4;
    (&kernelContext_97)->lines_0 = lines_4;
    (&kernelContext_97)->geometry_0 = geometry_4;
    (&kernelContext_97)->shots_0 = shots_4;
    (&kernelContext_97)->lp_0 = lp_4;
    (&kernelContext_97)->ext_0 = ext_5;
    (&kernelContext_97)->engine_contacts_0 = engine_contacts_4;
    (&kernelContext_97)->crush_0 = crush_4;
    (&kernelContext_97)->crush_rw_0 = crush_rw_4;
    (&kernelContext_97)->crush_tab_0 = crush_tab_4;
    threadgroup array<uint, int(1024)> g_scan_4;
    (&kernelContext_97)->g_scan_0 = &g_scan_4;
    threadgroup array<float, int(64)> g_il_best_4;
    (&kernelContext_97)->g_il_best_0 = &g_il_best_4;
    threadgroup array<float, int(256)> g_gi_x_4;
    (&kernelContext_97)->g_gi_x_0 = &g_gi_x_4;
    threadgroup array<float, int(256)> g_gi_m_4;
    (&kernelContext_97)->g_gi_m_0 = &g_gi_m_4;
    threadgroup array<uint, int(1280)> g_gi_lo_4;
    (&kernelContext_97)->g_gi_lo_0 = &g_gi_lo_4;
    threadgroup array<uint, int(1280)> g_gi_hi_4;
    (&kernelContext_97)->g_gi_hi_0 = &g_gi_hi_4;
    uint _S627 = id_3.x;
    if(_S627 < (params_4->chunk_count_0))
    {
        uint _S628 = a_view_0(&kernelContext_97);
        atomic_store_explicit((&kernelContext_97)->atom_0+(_S628 + _S627), 0U, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_stress_breaks(uint3 id_4 [[thread_position_in_grid]], FractureParams_0 constant* params_5 [[buffer(0)]], atomic<uint> device* atom_5 [[buffer(5)]], uint device* work_5 [[buffer(4)]], uint device* sort_5 [[buffer(11)]], packed_float4 device* loads_5 [[buffer(12)]], packed_float4 device* frames_5 [[buffer(6)]], packed_float4 device* bodies_5 [[buffer(7)]], packed_float4 device* chunks_5 [[buffer(1)]], Record_natural_0 device* manifolds_5 [[buffer(10)]], packed_uint4 device* bonds_5 [[buffer(2)]], uint device* args_5 [[buffer(13)]], uint device* info_5 [[buffer(15)]], ScanParams_0 constant* scan_5 [[buffer(14)]], packed_float4 device* parts_5 [[buffer(3)]], packed_float4 device* colliders_5 [[buffer(8)]], packed_uint4 device* collider_info_5 [[buffer(9)]], packed_float4 device* view_chunks_5 [[buffer(17)]], ViewParams_0 constant* view_5 [[buffer(16)]], packed_float4 device* objects_5 [[buffer(18)]], uint device* shot_bodies_5 [[buffer(20)]], float device* lines_5 [[buffer(19)]], packed_float4 device* geometry_5 [[buffer(21)]], packed_float4 device* shots_5 [[buffer(22)]], packed_float4 device* lp_5 [[buffer(24)]], packed_float4 device* ext_6 [[buffer(23)]], packed_float4 device* engine_contacts_5 [[buffer(25)]], CrushParams_0 constant* crush_5 [[buffer(28)]], packed_float4 device* crush_rw_5 [[buffer(27)]], packed_float4 device* crush_tab_5 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_98;
    (&kernelContext_98)->params_0 = params_5;
    (&kernelContext_98)->atom_0 = atom_5;
    (&kernelContext_98)->work_0 = work_5;
    (&kernelContext_98)->sort_0 = sort_5;
    (&kernelContext_98)->loads_0 = loads_5;
    (&kernelContext_98)->frames_0 = frames_5;
    (&kernelContext_98)->bodies_0 = bodies_5;
    (&kernelContext_98)->chunks_0 = chunks_5;
    (&kernelContext_98)->manifolds_0 = manifolds_5;
    (&kernelContext_98)->bonds_0 = bonds_5;
    (&kernelContext_98)->args_0 = args_5;
    (&kernelContext_98)->info_0 = info_5;
    (&kernelContext_98)->scan_0 = scan_5;
    (&kernelContext_98)->parts_0 = parts_5;
    (&kernelContext_98)->colliders_0 = colliders_5;
    (&kernelContext_98)->collider_info_0 = collider_info_5;
    (&kernelContext_98)->view_chunks_0 = view_chunks_5;
    (&kernelContext_98)->view_0 = view_5;
    (&kernelContext_98)->objects_0 = objects_5;
    (&kernelContext_98)->shot_bodies_0 = shot_bodies_5;
    (&kernelContext_98)->lines_0 = lines_5;
    (&kernelContext_98)->geometry_0 = geometry_5;
    (&kernelContext_98)->shots_0 = shots_5;
    (&kernelContext_98)->lp_0 = lp_5;
    (&kernelContext_98)->ext_0 = ext_6;
    (&kernelContext_98)->engine_contacts_0 = engine_contacts_5;
    (&kernelContext_98)->crush_0 = crush_5;
    (&kernelContext_98)->crush_rw_0 = crush_rw_5;
    (&kernelContext_98)->crush_tab_0 = crush_tab_5;
    threadgroup array<uint, int(1024)> g_scan_5;
    (&kernelContext_98)->g_scan_0 = &g_scan_5;
    threadgroup array<float, int(64)> g_il_best_5;
    (&kernelContext_98)->g_il_best_0 = &g_il_best_5;
    threadgroup array<float, int(256)> g_gi_x_5;
    (&kernelContext_98)->g_gi_x_0 = &g_gi_x_5;
    threadgroup array<float, int(256)> g_gi_m_5;
    (&kernelContext_98)->g_gi_m_0 = &g_gi_m_5;
    threadgroup array<uint, int(1280)> g_gi_lo_5;
    (&kernelContext_98)->g_gi_lo_0 = &g_gi_lo_5;
    threadgroup array<uint, int(1280)> g_gi_hi_5;
    (&kernelContext_98)->g_gi_hi_0 = &g_gi_hi_5;
    uint i_8 = id_4.x;
    bool _S629;
    if(i_8 >= (params_5->bond_used_0))
    {
        _S629 = true;
    }
    else
    {
        uint _S630 = w_alive_0(&kernelContext_98);
        _S629 = (*((&kernelContext_98)->work_0+(_S630 + i_8))) == 0U;
    }
    if(_S629)
    {
        return;
    }
    uint4 _S631 = uint4(*((&kernelContext_98)->bonds_0+i_8)) ;
    float capacity_0 = (as_type<float>((_S631.z)));
    if(capacity_0 <= 0.0f)
    {
        return;
    }
    uint _S632 = _S631.x;
    uint _S633 = _S631.y;
    uint u_6 = (as_type<uint>((max(max((float4(*((&kernelContext_98)->loads_0+_S632)) ).x, (float4(*((&kernelContext_98)->loads_0+_S633)) ).x), 0.0f) / capacity_0)));
    uint _S634 = a_view_0(&kernelContext_98);
    uint _S635 = atomic_fetch_max_explicit((&kernelContext_98)->atom_0+(_S634 + _S632), u_6, memory_order_relaxed);
    uint _S636 = atomic_fetch_max_explicit((&kernelContext_98)->atom_0+(_S634 + _S633), u_6, memory_order_relaxed);
    return;
}

[[kernel]] void fr_host_breaks(uint3 id_5 [[thread_position_in_grid]], FractureParams_0 constant* params_6 [[buffer(0)]], atomic<uint> device* atom_6 [[buffer(5)]], uint device* work_6 [[buffer(4)]], uint device* sort_6 [[buffer(11)]], packed_float4 device* loads_6 [[buffer(12)]], packed_float4 device* frames_6 [[buffer(6)]], packed_float4 device* bodies_6 [[buffer(7)]], packed_float4 device* chunks_6 [[buffer(1)]], Record_natural_0 device* manifolds_6 [[buffer(10)]], packed_uint4 device* bonds_6 [[buffer(2)]], uint device* args_6 [[buffer(13)]], uint device* info_6 [[buffer(15)]], ScanParams_0 constant* scan_6 [[buffer(14)]], packed_float4 device* parts_6 [[buffer(3)]], packed_float4 device* colliders_6 [[buffer(8)]], packed_uint4 device* collider_info_6 [[buffer(9)]], packed_float4 device* view_chunks_6 [[buffer(17)]], ViewParams_0 constant* view_6 [[buffer(16)]], packed_float4 device* objects_6 [[buffer(18)]], uint device* shot_bodies_6 [[buffer(20)]], float device* lines_6 [[buffer(19)]], packed_float4 device* geometry_6 [[buffer(21)]], packed_float4 device* shots_6 [[buffer(22)]], packed_float4 device* lp_6 [[buffer(24)]], packed_float4 device* ext_7 [[buffer(23)]], packed_float4 device* engine_contacts_6 [[buffer(25)]], CrushParams_0 constant* crush_6 [[buffer(28)]], packed_float4 device* crush_rw_6 [[buffer(27)]], packed_float4 device* crush_tab_6 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_99;
    (&kernelContext_99)->params_0 = params_6;
    (&kernelContext_99)->atom_0 = atom_6;
    (&kernelContext_99)->work_0 = work_6;
    (&kernelContext_99)->sort_0 = sort_6;
    (&kernelContext_99)->loads_0 = loads_6;
    (&kernelContext_99)->frames_0 = frames_6;
    (&kernelContext_99)->bodies_0 = bodies_6;
    (&kernelContext_99)->chunks_0 = chunks_6;
    (&kernelContext_99)->manifolds_0 = manifolds_6;
    (&kernelContext_99)->bonds_0 = bonds_6;
    (&kernelContext_99)->args_0 = args_6;
    (&kernelContext_99)->info_0 = info_6;
    (&kernelContext_99)->scan_0 = scan_6;
    (&kernelContext_99)->parts_0 = parts_6;
    (&kernelContext_99)->colliders_0 = colliders_6;
    (&kernelContext_99)->collider_info_0 = collider_info_6;
    (&kernelContext_99)->view_chunks_0 = view_chunks_6;
    (&kernelContext_99)->view_0 = view_6;
    (&kernelContext_99)->objects_0 = objects_6;
    (&kernelContext_99)->shot_bodies_0 = shot_bodies_6;
    (&kernelContext_99)->lines_0 = lines_6;
    (&kernelContext_99)->geometry_0 = geometry_6;
    (&kernelContext_99)->shots_0 = shots_6;
    (&kernelContext_99)->lp_0 = lp_6;
    (&kernelContext_99)->ext_0 = ext_7;
    (&kernelContext_99)->engine_contacts_0 = engine_contacts_6;
    (&kernelContext_99)->crush_0 = crush_6;
    (&kernelContext_99)->crush_rw_0 = crush_rw_6;
    (&kernelContext_99)->crush_tab_0 = crush_tab_6;
    threadgroup array<uint, int(1024)> g_scan_6;
    (&kernelContext_99)->g_scan_0 = &g_scan_6;
    threadgroup array<float, int(64)> g_il_best_6;
    (&kernelContext_99)->g_il_best_0 = &g_il_best_6;
    threadgroup array<float, int(256)> g_gi_x_6;
    (&kernelContext_99)->g_gi_x_0 = &g_gi_x_6;
    threadgroup array<float, int(256)> g_gi_m_6;
    (&kernelContext_99)->g_gi_m_0 = &g_gi_m_6;
    threadgroup array<uint, int(1280)> g_gi_lo_6;
    (&kernelContext_99)->g_gi_lo_0 = &g_gi_lo_6;
    threadgroup array<uint, int(1280)> g_gi_hi_6;
    (&kernelContext_99)->g_gi_hi_0 = &g_gi_hi_6;
    uint i_9 = id_5.x;
    uint _S637 = w_host_breaks_0(&kernelContext_99);
    if(i_9 >= (*((&kernelContext_99)->work_0+_S637)))
    {
        return;
    }
    uint device* _S638 = (&kernelContext_99)->work_0+(_S637 + 1U + i_9);
    uint b_35 = *_S638;
    bool _S639;
    if((*_S638) >= ((&kernelContext_99)->params_0->bond_count_0))
    {
        _S639 = true;
    }
    else
    {
        uint _S640 = w_alive_0(&kernelContext_99);
        _S639 = (*((&kernelContext_99)->work_0+(_S640 + b_35))) == 0U;
    }
    if(_S639)
    {
        return;
    }
    uint _S641 = w_alive_0(&kernelContext_99);
    *((&kernelContext_99)->work_0+(_S641 + b_35)) = 0U;
    uint _S642 = a_dirty_0(&kernelContext_99);
    uint _S643 = body_of_0((uint4(*((&kernelContext_99)->bonds_0+b_35)) ).x, &kernelContext_99);
    uint _S644 = atomic_fetch_or_explicit((&kernelContext_99)->atom_0+(_S642 + _S643), 1U, memory_order_relaxed);
    uint _S645 = a_counters_1(&kernelContext_99);
    uint _S646 = atomic_fetch_add_explicit((&kernelContext_99)->atom_0+_S645, 1U, memory_order_relaxed);
    uint _S647 = atomic_fetch_add_explicit((&kernelContext_99)->atom_0+(_S645 + 1U), 1U, memory_order_relaxed);
    event_broken_0(b_35, &kernelContext_99);
    return;
}

[[kernel]] void fr_frame_begin(uint3 id_6 [[thread_position_in_grid]], FractureParams_0 constant* params_7 [[buffer(0)]], atomic<uint> device* atom_7 [[buffer(5)]], uint device* work_7 [[buffer(4)]], uint device* sort_7 [[buffer(11)]], packed_float4 device* loads_7 [[buffer(12)]], packed_float4 device* frames_7 [[buffer(6)]], packed_float4 device* bodies_7 [[buffer(7)]], packed_float4 device* chunks_7 [[buffer(1)]], Record_natural_0 device* manifolds_7 [[buffer(10)]], packed_uint4 device* bonds_7 [[buffer(2)]], uint device* args_7 [[buffer(13)]], uint device* info_7 [[buffer(15)]], ScanParams_0 constant* scan_7 [[buffer(14)]], packed_float4 device* parts_7 [[buffer(3)]], packed_float4 device* colliders_7 [[buffer(8)]], packed_uint4 device* collider_info_7 [[buffer(9)]], packed_float4 device* view_chunks_7 [[buffer(17)]], ViewParams_0 constant* view_7 [[buffer(16)]], packed_float4 device* objects_7 [[buffer(18)]], uint device* shot_bodies_7 [[buffer(20)]], float device* lines_7 [[buffer(19)]], packed_float4 device* geometry_7 [[buffer(21)]], packed_float4 device* shots_7 [[buffer(22)]], packed_float4 device* lp_7 [[buffer(24)]], packed_float4 device* ext_8 [[buffer(23)]], packed_float4 device* engine_contacts_7 [[buffer(25)]], CrushParams_0 constant* crush_7 [[buffer(28)]], packed_float4 device* crush_rw_7 [[buffer(27)]], packed_float4 device* crush_tab_7 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_100;
    (&kernelContext_100)->params_0 = params_7;
    (&kernelContext_100)->atom_0 = atom_7;
    (&kernelContext_100)->work_0 = work_7;
    (&kernelContext_100)->sort_0 = sort_7;
    (&kernelContext_100)->loads_0 = loads_7;
    (&kernelContext_100)->frames_0 = frames_7;
    (&kernelContext_100)->bodies_0 = bodies_7;
    (&kernelContext_100)->chunks_0 = chunks_7;
    (&kernelContext_100)->manifolds_0 = manifolds_7;
    (&kernelContext_100)->bonds_0 = bonds_7;
    (&kernelContext_100)->args_0 = args_7;
    (&kernelContext_100)->info_0 = info_7;
    (&kernelContext_100)->scan_0 = scan_7;
    (&kernelContext_100)->parts_0 = parts_7;
    (&kernelContext_100)->colliders_0 = colliders_7;
    (&kernelContext_100)->collider_info_0 = collider_info_7;
    (&kernelContext_100)->view_chunks_0 = view_chunks_7;
    (&kernelContext_100)->view_0 = view_7;
    (&kernelContext_100)->objects_0 = objects_7;
    (&kernelContext_100)->shot_bodies_0 = shot_bodies_7;
    (&kernelContext_100)->lines_0 = lines_7;
    (&kernelContext_100)->geometry_0 = geometry_7;
    (&kernelContext_100)->shots_0 = shots_7;
    (&kernelContext_100)->lp_0 = lp_7;
    (&kernelContext_100)->ext_0 = ext_8;
    (&kernelContext_100)->engine_contacts_0 = engine_contacts_7;
    (&kernelContext_100)->crush_0 = crush_7;
    (&kernelContext_100)->crush_rw_0 = crush_rw_7;
    (&kernelContext_100)->crush_tab_0 = crush_tab_7;
    threadgroup array<uint, int(1024)> g_scan_7;
    (&kernelContext_100)->g_scan_0 = &g_scan_7;
    threadgroup array<float, int(64)> g_il_best_7;
    (&kernelContext_100)->g_il_best_0 = &g_il_best_7;
    threadgroup array<float, int(256)> g_gi_x_7;
    (&kernelContext_100)->g_gi_x_0 = &g_gi_x_7;
    threadgroup array<float, int(256)> g_gi_m_7;
    (&kernelContext_100)->g_gi_m_0 = &g_gi_m_7;
    threadgroup array<uint, int(1280)> g_gi_lo_7;
    (&kernelContext_100)->g_gi_lo_0 = &g_gi_lo_7;
    threadgroup array<uint, int(1280)> g_gi_hi_7;
    (&kernelContext_100)->g_gi_hi_0 = &g_gi_hi_7;
    uint _S648 = w_frame_0(&kernelContext_100);
    *((&kernelContext_100)->work_0+_S648) = 1U - *((&kernelContext_100)->work_0+_S648);
    uint _S649 = _S648 + 1U;
    *((&kernelContext_100)->work_0+_S649) = *((&kernelContext_100)->work_0+_S649) + 1U;
    uint _S650 = _S648 + 2U;
    *((&kernelContext_100)->work_0+_S650) = *((&kernelContext_100)->work_0+_S650) + 1U;
    return;
}

uint groups_of_0(uint n_3, uint size_0)
{
    uint _S651 = (n_3 + size_0 - 1U) / size_0;
    return _S651;
}

void set_args_0(uint at_8, uint x_3, KernelContext_0 thread* kernelContext_101)
{
    uint _S652 = 3U * at_8;
    *(kernelContext_101->args_0+_S652) = x_3;
    *(kernelContext_101->args_0+(_S652 + 1U)) = 1U;
    *(kernelContext_101->args_0+(_S652 + 2U)) = 1U;
    return;
}

[[kernel]] void fr_quiet(uint3 id_7 [[thread_position_in_grid]], FractureParams_0 constant* params_8 [[buffer(0)]], atomic<uint> device* atom_8 [[buffer(5)]], uint device* work_8 [[buffer(4)]], uint device* sort_8 [[buffer(11)]], packed_float4 device* loads_8 [[buffer(12)]], packed_float4 device* frames_8 [[buffer(6)]], packed_float4 device* bodies_8 [[buffer(7)]], packed_float4 device* chunks_8 [[buffer(1)]], Record_natural_0 device* manifolds_8 [[buffer(10)]], packed_uint4 device* bonds_8 [[buffer(2)]], uint device* args_8 [[buffer(13)]], uint device* info_8 [[buffer(15)]], ScanParams_0 constant* scan_8 [[buffer(14)]], packed_float4 device* parts_8 [[buffer(3)]], packed_float4 device* colliders_8 [[buffer(8)]], packed_uint4 device* collider_info_8 [[buffer(9)]], packed_float4 device* view_chunks_8 [[buffer(17)]], ViewParams_0 constant* view_8 [[buffer(16)]], packed_float4 device* objects_8 [[buffer(18)]], uint device* shot_bodies_8 [[buffer(20)]], float device* lines_8 [[buffer(19)]], packed_float4 device* geometry_8 [[buffer(21)]], packed_float4 device* shots_8 [[buffer(22)]], packed_float4 device* lp_8 [[buffer(24)]], packed_float4 device* ext_9 [[buffer(23)]], packed_float4 device* engine_contacts_8 [[buffer(25)]], CrushParams_0 constant* crush_8 [[buffer(28)]], packed_float4 device* crush_rw_8 [[buffer(27)]], packed_float4 device* crush_tab_8 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_102;
    (&kernelContext_102)->params_0 = params_8;
    (&kernelContext_102)->atom_0 = atom_8;
    (&kernelContext_102)->work_0 = work_8;
    (&kernelContext_102)->sort_0 = sort_8;
    (&kernelContext_102)->loads_0 = loads_8;
    (&kernelContext_102)->frames_0 = frames_8;
    (&kernelContext_102)->bodies_0 = bodies_8;
    (&kernelContext_102)->chunks_0 = chunks_8;
    (&kernelContext_102)->manifolds_0 = manifolds_8;
    (&kernelContext_102)->bonds_0 = bonds_8;
    (&kernelContext_102)->args_0 = args_8;
    (&kernelContext_102)->info_0 = info_8;
    (&kernelContext_102)->scan_0 = scan_8;
    (&kernelContext_102)->parts_0 = parts_8;
    (&kernelContext_102)->colliders_0 = colliders_8;
    (&kernelContext_102)->collider_info_0 = collider_info_8;
    (&kernelContext_102)->view_chunks_0 = view_chunks_8;
    (&kernelContext_102)->view_0 = view_8;
    (&kernelContext_102)->objects_0 = objects_8;
    (&kernelContext_102)->shot_bodies_0 = shot_bodies_8;
    (&kernelContext_102)->lines_0 = lines_8;
    (&kernelContext_102)->geometry_0 = geometry_8;
    (&kernelContext_102)->shots_0 = shots_8;
    (&kernelContext_102)->lp_0 = lp_8;
    (&kernelContext_102)->ext_0 = ext_9;
    (&kernelContext_102)->engine_contacts_0 = engine_contacts_8;
    (&kernelContext_102)->crush_0 = crush_8;
    (&kernelContext_102)->crush_rw_0 = crush_rw_8;
    (&kernelContext_102)->crush_tab_0 = crush_tab_8;
    threadgroup array<uint, int(1024)> g_scan_8;
    (&kernelContext_102)->g_scan_0 = &g_scan_8;
    threadgroup array<float, int(64)> g_il_best_8;
    (&kernelContext_102)->g_il_best_0 = &g_il_best_8;
    threadgroup array<float, int(256)> g_gi_x_8;
    (&kernelContext_102)->g_gi_x_0 = &g_gi_x_8;
    threadgroup array<float, int(256)> g_gi_m_8;
    (&kernelContext_102)->g_gi_m_0 = &g_gi_m_8;
    threadgroup array<uint, int(1280)> g_gi_lo_8;
    (&kernelContext_102)->g_gi_lo_0 = &g_gi_lo_8;
    threadgroup array<uint, int(1280)> g_gi_hi_8;
    (&kernelContext_102)->g_gi_hi_0 = &g_gi_hi_8;
    uint _S653 = groups_of_0(params_8->chunk_used_0, 64U);
    set_args_0(17U, _S653, &kernelContext_102);
    uint _S654 = groups_of_0((&kernelContext_102)->params_0->bond_used_0, 64U);
    set_args_0(18U, _S654, &kernelContext_102);
    uint device* _S655 = (&kernelContext_102)->args_0+72U;
    uint _S656 = a_counters_1(&kernelContext_102);
    uint _S657 = _S656 + 5U;
    uint _S658 = frame_parity_0(&kernelContext_102);
    uint _S659 = atomic_load_explicit((&kernelContext_102)->atom_0+(_S657 + _S658), memory_order_relaxed);
    int _S660;
    if(_S659 == 0U)
    {
        _S660 = int(1);
    }
    else
    {
        _S660 = int(0);
    }
    *_S655 = uint(_S660);
    return;
}

[[kernel]] void fr_gate(uint3 id_8 [[thread_position_in_grid]], FractureParams_0 constant* params_9 [[buffer(0)]], atomic<uint> device* atom_9 [[buffer(5)]], uint device* work_9 [[buffer(4)]], uint device* sort_9 [[buffer(11)]], packed_float4 device* loads_9 [[buffer(12)]], packed_float4 device* frames_9 [[buffer(6)]], packed_float4 device* bodies_9 [[buffer(7)]], packed_float4 device* chunks_9 [[buffer(1)]], Record_natural_0 device* manifolds_9 [[buffer(10)]], packed_uint4 device* bonds_9 [[buffer(2)]], uint device* args_9 [[buffer(13)]], uint device* info_9 [[buffer(15)]], ScanParams_0 constant* scan_9 [[buffer(14)]], packed_float4 device* parts_9 [[buffer(3)]], packed_float4 device* colliders_9 [[buffer(8)]], packed_uint4 device* collider_info_9 [[buffer(9)]], packed_float4 device* view_chunks_9 [[buffer(17)]], ViewParams_0 constant* view_9 [[buffer(16)]], packed_float4 device* objects_9 [[buffer(18)]], uint device* shot_bodies_9 [[buffer(20)]], float device* lines_9 [[buffer(19)]], packed_float4 device* geometry_9 [[buffer(21)]], packed_float4 device* shots_9 [[buffer(22)]], packed_float4 device* lp_9 [[buffer(24)]], packed_float4 device* ext_10 [[buffer(23)]], packed_float4 device* engine_contacts_9 [[buffer(25)]], CrushParams_0 constant* crush_9 [[buffer(28)]], packed_float4 device* crush_rw_9 [[buffer(27)]], packed_float4 device* crush_tab_9 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_103;
    (&kernelContext_103)->params_0 = params_9;
    (&kernelContext_103)->atom_0 = atom_9;
    (&kernelContext_103)->work_0 = work_9;
    (&kernelContext_103)->sort_0 = sort_9;
    (&kernelContext_103)->loads_0 = loads_9;
    (&kernelContext_103)->frames_0 = frames_9;
    (&kernelContext_103)->bodies_0 = bodies_9;
    (&kernelContext_103)->chunks_0 = chunks_9;
    (&kernelContext_103)->manifolds_0 = manifolds_9;
    (&kernelContext_103)->bonds_0 = bonds_9;
    (&kernelContext_103)->args_0 = args_9;
    (&kernelContext_103)->info_0 = info_9;
    (&kernelContext_103)->scan_0 = scan_9;
    (&kernelContext_103)->parts_0 = parts_9;
    (&kernelContext_103)->colliders_0 = colliders_9;
    (&kernelContext_103)->collider_info_0 = collider_info_9;
    (&kernelContext_103)->view_chunks_0 = view_chunks_9;
    (&kernelContext_103)->view_0 = view_9;
    (&kernelContext_103)->objects_0 = objects_9;
    (&kernelContext_103)->shot_bodies_0 = shot_bodies_9;
    (&kernelContext_103)->lines_0 = lines_9;
    (&kernelContext_103)->geometry_0 = geometry_9;
    (&kernelContext_103)->shots_0 = shots_9;
    (&kernelContext_103)->lp_0 = lp_9;
    (&kernelContext_103)->ext_0 = ext_10;
    (&kernelContext_103)->engine_contacts_0 = engine_contacts_9;
    (&kernelContext_103)->crush_0 = crush_9;
    (&kernelContext_103)->crush_rw_0 = crush_rw_9;
    (&kernelContext_103)->crush_tab_0 = crush_tab_9;
    threadgroup array<uint, int(1024)> g_scan_9;
    (&kernelContext_103)->g_scan_0 = &g_scan_9;
    threadgroup array<float, int(64)> g_il_best_9;
    (&kernelContext_103)->g_il_best_0 = &g_il_best_9;
    threadgroup array<float, int(256)> g_gi_x_9;
    (&kernelContext_103)->g_gi_x_0 = &g_gi_x_9;
    threadgroup array<float, int(256)> g_gi_m_9;
    (&kernelContext_103)->g_gi_m_0 = &g_gi_m_9;
    threadgroup array<uint, int(1280)> g_gi_lo_9;
    (&kernelContext_103)->g_gi_lo_0 = &g_gi_lo_9;
    threadgroup array<uint, int(1280)> g_gi_hi_9;
    (&kernelContext_103)->g_gi_hi_0 = &g_gi_hi_9;
    uint _S661 = a_counters_1(&kernelContext_103);
    uint _S662 = atomic_load_explicit((&kernelContext_103)->atom_0+_S661, memory_order_relaxed);
    bool run_0 = _S662 != 0U;
    atomic_store_explicit((&kernelContext_103)->atom_0+_S661, 0U, memory_order_relaxed);
    uint _S663 = _S661 + 5U;
    uint _S664 = frame_parity_0(&kernelContext_103);
    atomic_store_explicit((&kernelContext_103)->atom_0+(_S663 + _S664), 0U, memory_order_relaxed);
    if(run_0)
    {
        uint _S665 = atomic_fetch_add_explicit((&kernelContext_103)->atom_0+(_S661 + 4U), 1U, memory_order_relaxed);
    }
    uint _S666;
    if(run_0)
    {
        uint _S667 = groups_of_0((&kernelContext_103)->params_0->chunk_used_0, 64U);
        _S666 = _S667;
    }
    else
    {
        _S666 = 0U;
    }
    set_args_0(0U, _S666, &kernelContext_103);
    if(run_0)
    {
        uint _S668 = groups_of_0((&kernelContext_103)->params_0->bond_used_0, 64U);
        _S666 = _S668;
    }
    else
    {
        _S666 = 0U;
    }
    set_args_0(1U, _S666, &kernelContext_103);
    if(run_0)
    {
        uint _S669 = groups_of_0((&kernelContext_103)->params_0->body_count_0, 64U);
        _S666 = _S669;
    }
    else
    {
        _S666 = 0U;
    }
    set_args_0(2U, _S666, &kernelContext_103);
    if(run_0)
    {
        uint _S670 = groups_of_0((&kernelContext_103)->params_0->chunk_used_0, 1024U);
        _S666 = _S670;
    }
    else
    {
        _S666 = 0U;
    }
    set_args_0(3U, _S666, &kernelContext_103);
    if(run_0)
    {
        uint _S671 = groups_of_0((&kernelContext_103)->params_0->body_count_0, 1024U);
        _S666 = _S671;
    }
    else
    {
        _S666 = 0U;
    }
    set_args_0(4U, _S666, &kernelContext_103);
    int _S672;
    if(run_0)
    {
        _S672 = int(1);
    }
    else
    {
        _S672 = int(0);
    }
    set_args_0(5U, uint(_S672), &kernelContext_103);
    return;
}

uint a_parent_0()
{
    return 0U;
}

uint a_count_0(KernelContext_0 thread* kernelContext_104)
{
    return kernelContext_104->params_0->chunk_count_0;
}

uint a_anchor_0(KernelContext_0 thread* kernelContext_105)
{
    return 2U * kernelContext_105->params_0->chunk_count_0;
}

[[kernel]] void fr_uf_init(uint3 id_9 [[thread_position_in_grid]], FractureParams_0 constant* params_10 [[buffer(0)]], atomic<uint> device* atom_10 [[buffer(5)]], uint device* work_10 [[buffer(4)]], uint device* sort_10 [[buffer(11)]], packed_float4 device* loads_10 [[buffer(12)]], packed_float4 device* frames_10 [[buffer(6)]], packed_float4 device* bodies_10 [[buffer(7)]], packed_float4 device* chunks_10 [[buffer(1)]], Record_natural_0 device* manifolds_10 [[buffer(10)]], packed_uint4 device* bonds_10 [[buffer(2)]], uint device* args_10 [[buffer(13)]], uint device* info_10 [[buffer(15)]], ScanParams_0 constant* scan_10 [[buffer(14)]], packed_float4 device* parts_10 [[buffer(3)]], packed_float4 device* colliders_10 [[buffer(8)]], packed_uint4 device* collider_info_10 [[buffer(9)]], packed_float4 device* view_chunks_10 [[buffer(17)]], ViewParams_0 constant* view_10 [[buffer(16)]], packed_float4 device* objects_10 [[buffer(18)]], uint device* shot_bodies_10 [[buffer(20)]], float device* lines_10 [[buffer(19)]], packed_float4 device* geometry_10 [[buffer(21)]], packed_float4 device* shots_10 [[buffer(22)]], packed_float4 device* lp_10 [[buffer(24)]], packed_float4 device* ext_11 [[buffer(23)]], packed_float4 device* engine_contacts_10 [[buffer(25)]], CrushParams_0 constant* crush_10 [[buffer(28)]], packed_float4 device* crush_rw_10 [[buffer(27)]], packed_float4 device* crush_tab_10 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_106;
    (&kernelContext_106)->params_0 = params_10;
    (&kernelContext_106)->atom_0 = atom_10;
    (&kernelContext_106)->work_0 = work_10;
    (&kernelContext_106)->sort_0 = sort_10;
    (&kernelContext_106)->loads_0 = loads_10;
    (&kernelContext_106)->frames_0 = frames_10;
    (&kernelContext_106)->bodies_0 = bodies_10;
    (&kernelContext_106)->chunks_0 = chunks_10;
    (&kernelContext_106)->manifolds_0 = manifolds_10;
    (&kernelContext_106)->bonds_0 = bonds_10;
    (&kernelContext_106)->args_0 = args_10;
    (&kernelContext_106)->info_0 = info_10;
    (&kernelContext_106)->scan_0 = scan_10;
    (&kernelContext_106)->parts_0 = parts_10;
    (&kernelContext_106)->colliders_0 = colliders_10;
    (&kernelContext_106)->collider_info_0 = collider_info_10;
    (&kernelContext_106)->view_chunks_0 = view_chunks_10;
    (&kernelContext_106)->view_0 = view_10;
    (&kernelContext_106)->objects_0 = objects_10;
    (&kernelContext_106)->shot_bodies_0 = shot_bodies_10;
    (&kernelContext_106)->lines_0 = lines_10;
    (&kernelContext_106)->geometry_0 = geometry_10;
    (&kernelContext_106)->shots_0 = shots_10;
    (&kernelContext_106)->lp_0 = lp_10;
    (&kernelContext_106)->ext_0 = ext_11;
    (&kernelContext_106)->engine_contacts_0 = engine_contacts_10;
    (&kernelContext_106)->crush_0 = crush_10;
    (&kernelContext_106)->crush_rw_0 = crush_rw_10;
    (&kernelContext_106)->crush_tab_0 = crush_tab_10;
    threadgroup array<uint, int(1024)> g_scan_10;
    (&kernelContext_106)->g_scan_0 = &g_scan_10;
    threadgroup array<float, int(64)> g_il_best_10;
    (&kernelContext_106)->g_il_best_0 = &g_il_best_10;
    threadgroup array<float, int(256)> g_gi_x_10;
    (&kernelContext_106)->g_gi_x_0 = &g_gi_x_10;
    threadgroup array<float, int(256)> g_gi_m_10;
    (&kernelContext_106)->g_gi_m_0 = &g_gi_m_10;
    threadgroup array<uint, int(1280)> g_gi_lo_10;
    (&kernelContext_106)->g_gi_lo_0 = &g_gi_lo_10;
    threadgroup array<uint, int(1280)> g_gi_hi_10;
    (&kernelContext_106)->g_gi_hi_0 = &g_gi_hi_10;
    uint c_7 = id_9.x;
    bool _S673 = live_0(c_7, &kernelContext_106);
    bool _S674;
    if(!_S673)
    {
        _S674 = true;
    }
    else
    {
        uint _S675 = body_of_0(c_7, &kernelContext_106);
        bool _S676 = dirty_0(_S675, &kernelContext_106);
        _S674 = !_S676;
    }
    if(_S674)
    {
        return;
    }
    atomic_store_explicit((&kernelContext_106)->atom_0+(a_parent_0() + c_7), c_7, memory_order_relaxed);
    uint _S677 = a_count_0(&kernelContext_106);
    atomic_store_explicit((&kernelContext_106)->atom_0+(_S677 + c_7), 0U, memory_order_relaxed);
    uint _S678 = a_anchor_0(&kernelContext_106);
    atomic_store_explicit((&kernelContext_106)->atom_0+(_S678 + c_7), 0U, memory_order_relaxed);
    uint w_3 = 0U;
    for(;;)
    {
        if(w_3 < 20U)
        {
        }
        else
        {
            break;
        }
        uint _S679 = a_sums_0(&kernelContext_106);
        atomic_store_explicit((&kernelContext_106)->atom_0+(_S679 + 20U * c_7 + w_3), 0U, memory_order_relaxed);
        w_3 = w_3 + 1U;
    }
    return;
}

[[kernel]] void fr_body_init(uint3 id_10 [[thread_position_in_grid]], FractureParams_0 constant* params_11 [[buffer(0)]], atomic<uint> device* atom_11 [[buffer(5)]], uint device* work_11 [[buffer(4)]], uint device* sort_11 [[buffer(11)]], packed_float4 device* loads_11 [[buffer(12)]], packed_float4 device* frames_11 [[buffer(6)]], packed_float4 device* bodies_11 [[buffer(7)]], packed_float4 device* chunks_11 [[buffer(1)]], Record_natural_0 device* manifolds_11 [[buffer(10)]], packed_uint4 device* bonds_11 [[buffer(2)]], uint device* args_11 [[buffer(13)]], uint device* info_11 [[buffer(15)]], ScanParams_0 constant* scan_11 [[buffer(14)]], packed_float4 device* parts_11 [[buffer(3)]], packed_float4 device* colliders_11 [[buffer(8)]], packed_uint4 device* collider_info_11 [[buffer(9)]], packed_float4 device* view_chunks_11 [[buffer(17)]], ViewParams_0 constant* view_11 [[buffer(16)]], packed_float4 device* objects_11 [[buffer(18)]], uint device* shot_bodies_11 [[buffer(20)]], float device* lines_11 [[buffer(19)]], packed_float4 device* geometry_11 [[buffer(21)]], packed_float4 device* shots_11 [[buffer(22)]], packed_float4 device* lp_11 [[buffer(24)]], packed_float4 device* ext_12 [[buffer(23)]], packed_float4 device* engine_contacts_11 [[buffer(25)]], CrushParams_0 constant* crush_11 [[buffer(28)]], packed_float4 device* crush_rw_11 [[buffer(27)]], packed_float4 device* crush_tab_11 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_107;
    (&kernelContext_107)->params_0 = params_11;
    (&kernelContext_107)->atom_0 = atom_11;
    (&kernelContext_107)->work_0 = work_11;
    (&kernelContext_107)->sort_0 = sort_11;
    (&kernelContext_107)->loads_0 = loads_11;
    (&kernelContext_107)->frames_0 = frames_11;
    (&kernelContext_107)->bodies_0 = bodies_11;
    (&kernelContext_107)->chunks_0 = chunks_11;
    (&kernelContext_107)->manifolds_0 = manifolds_11;
    (&kernelContext_107)->bonds_0 = bonds_11;
    (&kernelContext_107)->args_0 = args_11;
    (&kernelContext_107)->info_0 = info_11;
    (&kernelContext_107)->scan_0 = scan_11;
    (&kernelContext_107)->parts_0 = parts_11;
    (&kernelContext_107)->colliders_0 = colliders_11;
    (&kernelContext_107)->collider_info_0 = collider_info_11;
    (&kernelContext_107)->view_chunks_0 = view_chunks_11;
    (&kernelContext_107)->view_0 = view_11;
    (&kernelContext_107)->objects_0 = objects_11;
    (&kernelContext_107)->shot_bodies_0 = shot_bodies_11;
    (&kernelContext_107)->lines_0 = lines_11;
    (&kernelContext_107)->geometry_0 = geometry_11;
    (&kernelContext_107)->shots_0 = shots_11;
    (&kernelContext_107)->lp_0 = lp_11;
    (&kernelContext_107)->ext_0 = ext_12;
    (&kernelContext_107)->engine_contacts_0 = engine_contacts_11;
    (&kernelContext_107)->crush_0 = crush_11;
    (&kernelContext_107)->crush_rw_0 = crush_rw_11;
    (&kernelContext_107)->crush_tab_0 = crush_tab_11;
    threadgroup array<uint, int(1024)> g_scan_11;
    (&kernelContext_107)->g_scan_0 = &g_scan_11;
    threadgroup array<float, int(64)> g_il_best_11;
    (&kernelContext_107)->g_il_best_0 = &g_il_best_11;
    threadgroup array<float, int(256)> g_gi_x_11;
    (&kernelContext_107)->g_gi_x_0 = &g_gi_x_11;
    threadgroup array<float, int(256)> g_gi_m_11;
    (&kernelContext_107)->g_gi_m_0 = &g_gi_m_11;
    threadgroup array<uint, int(1280)> g_gi_lo_11;
    (&kernelContext_107)->g_gi_lo_0 = &g_gi_lo_11;
    threadgroup array<uint, int(1280)> g_gi_hi_11;
    (&kernelContext_107)->g_gi_hi_0 = &g_gi_hi_11;
    uint s_7 = id_10.x;
    bool _S680;
    if(s_7 >= (params_11->body_count_0))
    {
        _S680 = true;
    }
    else
    {
        bool _S681 = dirty_0(s_7, &kernelContext_107);
        _S680 = !_S681;
    }
    if(_S680)
    {
        return;
    }
    uint _S682 = a_best_count_0(&kernelContext_107);
    atomic_store_explicit((&kernelContext_107)->atom_0+(_S682 + s_7), 0U, memory_order_relaxed);
    uint _S683 = a_best_root_0(&kernelContext_107);
    atomic_store_explicit((&kernelContext_107)->atom_0+(_S683 + s_7), 4294967295U, memory_order_relaxed);
    return;
}

uint find_0(uint x_4, KernelContext_0 thread* kernelContext_108)
{
    uint _S684 = a_parent_0();
    uint _S685 = atomic_load_explicit(kernelContext_108->atom_0+(_S684 + x_4), memory_order_relaxed);
    uint p_11 = _S685;
    uint _S686 = x_4;
    uint guard_0 = 0U;
    for(;;)
    {
        bool _S687;
        if(guard_0 < 1048576U)
        {
            _S687 = p_11 != _S686;
        }
        else
        {
            _S687 = false;
        }
        if(_S687)
        {
        }
        else
        {
            break;
        }
        uint gp_0 = atomic_load_explicit(kernelContext_108->atom_0+(_S684 + p_11), memory_order_relaxed);
        if(gp_0 != p_11)
        {
            uint _S688;
            {
            uint _metal_cas_comparand = p_11;
            atomic_compare_exchange_weak_explicit(kernelContext_108->atom_0+(_S684 + _S686), &_metal_cas_comparand, gp_0, memory_order_relaxed, memory_order_relaxed);
            _S688 = _metal_cas_comparand;
            }
        }
        uint _S689 = guard_0 + 1U;
        _S686 = p_11;
        p_11 = gp_0;
        guard_0 = _S689;
    }
    if(p_11 != _S686)
    {
        uint _S690 = a_counters_1(kernelContext_108);
        uint _S691 = atomic_fetch_or_explicit(kernelContext_108->atom_0+(_S690 + 3U), 4U, memory_order_relaxed);
    }
    return _S686;
}

[[kernel]] void fr_uf_union(uint3 id_11 [[thread_position_in_grid]], FractureParams_0 constant* params_12 [[buffer(0)]], atomic<uint> device* atom_12 [[buffer(5)]], uint device* work_12 [[buffer(4)]], uint device* sort_12 [[buffer(11)]], packed_float4 device* loads_12 [[buffer(12)]], packed_float4 device* frames_12 [[buffer(6)]], packed_float4 device* bodies_12 [[buffer(7)]], packed_float4 device* chunks_12 [[buffer(1)]], Record_natural_0 device* manifolds_12 [[buffer(10)]], packed_uint4 device* bonds_12 [[buffer(2)]], uint device* args_12 [[buffer(13)]], uint device* info_12 [[buffer(15)]], ScanParams_0 constant* scan_12 [[buffer(14)]], packed_float4 device* parts_12 [[buffer(3)]], packed_float4 device* colliders_12 [[buffer(8)]], packed_uint4 device* collider_info_12 [[buffer(9)]], packed_float4 device* view_chunks_12 [[buffer(17)]], ViewParams_0 constant* view_12 [[buffer(16)]], packed_float4 device* objects_12 [[buffer(18)]], uint device* shot_bodies_12 [[buffer(20)]], float device* lines_12 [[buffer(19)]], packed_float4 device* geometry_12 [[buffer(21)]], packed_float4 device* shots_12 [[buffer(22)]], packed_float4 device* lp_12 [[buffer(24)]], packed_float4 device* ext_13 [[buffer(23)]], packed_float4 device* engine_contacts_12 [[buffer(25)]], CrushParams_0 constant* crush_12 [[buffer(28)]], packed_float4 device* crush_rw_12 [[buffer(27)]], packed_float4 device* crush_tab_12 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_109;
    (&kernelContext_109)->params_0 = params_12;
    (&kernelContext_109)->atom_0 = atom_12;
    (&kernelContext_109)->work_0 = work_12;
    (&kernelContext_109)->sort_0 = sort_12;
    (&kernelContext_109)->loads_0 = loads_12;
    (&kernelContext_109)->frames_0 = frames_12;
    (&kernelContext_109)->bodies_0 = bodies_12;
    (&kernelContext_109)->chunks_0 = chunks_12;
    (&kernelContext_109)->manifolds_0 = manifolds_12;
    (&kernelContext_109)->bonds_0 = bonds_12;
    (&kernelContext_109)->args_0 = args_12;
    (&kernelContext_109)->info_0 = info_12;
    (&kernelContext_109)->scan_0 = scan_12;
    (&kernelContext_109)->parts_0 = parts_12;
    (&kernelContext_109)->colliders_0 = colliders_12;
    (&kernelContext_109)->collider_info_0 = collider_info_12;
    (&kernelContext_109)->view_chunks_0 = view_chunks_12;
    (&kernelContext_109)->view_0 = view_12;
    (&kernelContext_109)->objects_0 = objects_12;
    (&kernelContext_109)->shot_bodies_0 = shot_bodies_12;
    (&kernelContext_109)->lines_0 = lines_12;
    (&kernelContext_109)->geometry_0 = geometry_12;
    (&kernelContext_109)->shots_0 = shots_12;
    (&kernelContext_109)->lp_0 = lp_12;
    (&kernelContext_109)->ext_0 = ext_13;
    (&kernelContext_109)->engine_contacts_0 = engine_contacts_12;
    (&kernelContext_109)->crush_0 = crush_12;
    (&kernelContext_109)->crush_rw_0 = crush_rw_12;
    (&kernelContext_109)->crush_tab_0 = crush_tab_12;
    threadgroup array<uint, int(1024)> g_scan_12;
    (&kernelContext_109)->g_scan_0 = &g_scan_12;
    threadgroup array<float, int(64)> g_il_best_12;
    (&kernelContext_109)->g_il_best_0 = &g_il_best_12;
    threadgroup array<float, int(256)> g_gi_x_12;
    (&kernelContext_109)->g_gi_x_0 = &g_gi_x_12;
    threadgroup array<float, int(256)> g_gi_m_12;
    (&kernelContext_109)->g_gi_m_0 = &g_gi_m_12;
    threadgroup array<uint, int(1280)> g_gi_lo_12;
    (&kernelContext_109)->g_gi_lo_0 = &g_gi_lo_12;
    threadgroup array<uint, int(1280)> g_gi_hi_12;
    (&kernelContext_109)->g_gi_hi_0 = &g_gi_hi_12;
    uint i_10 = id_11.x;
    bool _S692;
    if(i_10 >= (params_12->bond_used_0))
    {
        _S692 = true;
    }
    else
    {
        uint _S693 = w_alive_0(&kernelContext_109);
        _S692 = (*((&kernelContext_109)->work_0+(_S693 + i_10))) == 0U;
    }
    if(_S692)
    {
        return;
    }
    uint4 _S694 = uint4(*((&kernelContext_109)->bonds_0+i_10)) ;
    uint _S695 = _S694.x;
    uint _S696 = body_of_0(_S695, &kernelContext_109);
    bool _S697 = dirty_0(_S696, &kernelContext_109);
    if(!_S697)
    {
        return;
    }
    uint _S698 = _S694.y;
    uint a_6 = _S695;
    uint b_36 = _S698;
    uint guard_1 = 0U;
    for(;;)
    {
        if(guard_1 < 4096U)
        {
        }
        else
        {
            break;
        }
        uint _S699 = find_0(a_6, &kernelContext_109);
        uint _S700 = find_0(b_36, &kernelContext_109);
        if(_S699 == _S700)
        {
            return;
        }
        uint _S701 = max(_S699, _S700);
        uint _S702 = min(_S699, _S700);
        uint was_0;
        {
        uint _metal_cas_comparand = _S701;
        atomic_compare_exchange_weak_explicit((&kernelContext_109)->atom_0+(a_parent_0() + _S701), &_metal_cas_comparand, _S702, memory_order_relaxed, memory_order_relaxed);
        was_0 = _metal_cas_comparand;
        }
        if(was_0 == _S701)
        {
            return;
        }
        uint _S703 = guard_1 + 1U;
        a_6 = _S701;
        b_36 = _S702;
        guard_1 = _S703;
    }
    uint _S704 = a_counters_1(&kernelContext_109);
    uint _S705 = atomic_fetch_or_explicit((&kernelContext_109)->atom_0+(_S704 + 3U), 4U, memory_order_relaxed);
    return;
}

[[kernel]] void fr_uf_flatten(uint3 id_12 [[thread_position_in_grid]], FractureParams_0 constant* params_13 [[buffer(0)]], atomic<uint> device* atom_13 [[buffer(5)]], uint device* work_13 [[buffer(4)]], uint device* sort_13 [[buffer(11)]], packed_float4 device* loads_13 [[buffer(12)]], packed_float4 device* frames_13 [[buffer(6)]], packed_float4 device* bodies_13 [[buffer(7)]], packed_float4 device* chunks_13 [[buffer(1)]], Record_natural_0 device* manifolds_13 [[buffer(10)]], packed_uint4 device* bonds_13 [[buffer(2)]], uint device* args_13 [[buffer(13)]], uint device* info_13 [[buffer(15)]], ScanParams_0 constant* scan_13 [[buffer(14)]], packed_float4 device* parts_13 [[buffer(3)]], packed_float4 device* colliders_13 [[buffer(8)]], packed_uint4 device* collider_info_13 [[buffer(9)]], packed_float4 device* view_chunks_13 [[buffer(17)]], ViewParams_0 constant* view_13 [[buffer(16)]], packed_float4 device* objects_13 [[buffer(18)]], uint device* shot_bodies_13 [[buffer(20)]], float device* lines_13 [[buffer(19)]], packed_float4 device* geometry_13 [[buffer(21)]], packed_float4 device* shots_13 [[buffer(22)]], packed_float4 device* lp_13 [[buffer(24)]], packed_float4 device* ext_14 [[buffer(23)]], packed_float4 device* engine_contacts_13 [[buffer(25)]], CrushParams_0 constant* crush_13 [[buffer(28)]], packed_float4 device* crush_rw_13 [[buffer(27)]], packed_float4 device* crush_tab_13 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_110;
    (&kernelContext_110)->params_0 = params_13;
    (&kernelContext_110)->atom_0 = atom_13;
    (&kernelContext_110)->work_0 = work_13;
    (&kernelContext_110)->sort_0 = sort_13;
    (&kernelContext_110)->loads_0 = loads_13;
    (&kernelContext_110)->frames_0 = frames_13;
    (&kernelContext_110)->bodies_0 = bodies_13;
    (&kernelContext_110)->chunks_0 = chunks_13;
    (&kernelContext_110)->manifolds_0 = manifolds_13;
    (&kernelContext_110)->bonds_0 = bonds_13;
    (&kernelContext_110)->args_0 = args_13;
    (&kernelContext_110)->info_0 = info_13;
    (&kernelContext_110)->scan_0 = scan_13;
    (&kernelContext_110)->parts_0 = parts_13;
    (&kernelContext_110)->colliders_0 = colliders_13;
    (&kernelContext_110)->collider_info_0 = collider_info_13;
    (&kernelContext_110)->view_chunks_0 = view_chunks_13;
    (&kernelContext_110)->view_0 = view_13;
    (&kernelContext_110)->objects_0 = objects_13;
    (&kernelContext_110)->shot_bodies_0 = shot_bodies_13;
    (&kernelContext_110)->lines_0 = lines_13;
    (&kernelContext_110)->geometry_0 = geometry_13;
    (&kernelContext_110)->shots_0 = shots_13;
    (&kernelContext_110)->lp_0 = lp_13;
    (&kernelContext_110)->ext_0 = ext_14;
    (&kernelContext_110)->engine_contacts_0 = engine_contacts_13;
    (&kernelContext_110)->crush_0 = crush_13;
    (&kernelContext_110)->crush_rw_0 = crush_rw_13;
    (&kernelContext_110)->crush_tab_0 = crush_tab_13;
    threadgroup array<uint, int(1024)> g_scan_13;
    (&kernelContext_110)->g_scan_0 = &g_scan_13;
    threadgroup array<float, int(64)> g_il_best_13;
    (&kernelContext_110)->g_il_best_0 = &g_il_best_13;
    threadgroup array<float, int(256)> g_gi_x_13;
    (&kernelContext_110)->g_gi_x_0 = &g_gi_x_13;
    threadgroup array<float, int(256)> g_gi_m_13;
    (&kernelContext_110)->g_gi_m_0 = &g_gi_m_13;
    threadgroup array<uint, int(1280)> g_gi_lo_13;
    (&kernelContext_110)->g_gi_lo_0 = &g_gi_lo_13;
    threadgroup array<uint, int(1280)> g_gi_hi_13;
    (&kernelContext_110)->g_gi_hi_0 = &g_gi_hi_13;
    uint c_8 = id_12.x;
    bool _S706 = live_0(c_8, &kernelContext_110);
    bool _S707;
    if(!_S706)
    {
        _S707 = true;
    }
    else
    {
        uint _S708 = body_of_0(c_8, &kernelContext_110);
        bool _S709 = dirty_0(_S708, &kernelContext_110);
        _S707 = !_S709;
    }
    if(_S707)
    {
        return;
    }
    uint _S710 = find_0(c_8, &kernelContext_110);
    uint _S711 = w_label_0(&kernelContext_110);
    *((&kernelContext_110)->work_0+(_S711 + c_8)) = _S710;
    uint _S712 = a_count_0(&kernelContext_110);
    uint _S713 = atomic_fetch_add_explicit((&kernelContext_110)->atom_0+(_S712 + _S710), 1U, memory_order_relaxed);
    if(((&kernelContext_110)->info_0[c_8] & 1U) != 0U)
    {
        uint _S714 = a_anchor_0(&kernelContext_110);
        uint _S715 = atomic_fetch_or_explicit((&kernelContext_110)->atom_0+(_S714 + _S710), 1U, memory_order_relaxed);
    }
    uint _S716 = 4U * c_8;
    float4 _S717 = float4(*((&kernelContext_110)->chunks_0+_S716)) ;
    float4 _S718 = float4(*((&kernelContext_110)->chunks_0+(_S716 + 1U))) ;
    float4 _S719 = float4(*((&kernelContext_110)->chunks_0+(_S716 + 2U))) ;
    float m_2 = _S717.w;
    float3 d_19 = _S717.xyz - (float4(*((&kernelContext_110)->chunks_0+4U * _S710)) ).xyz;
    float dd_0 = dot(d_19, d_19);
    uint _S720 = a_sums_0(&kernelContext_110);
    uint at_9 = _S720 + 20U * _S710;
    add64_0(at_9, m_2, (&kernelContext_110)->params_0->scale_m_0, &kernelContext_110);
    float _S721 = d_19.x;
    float _S722 = m_2 * _S721;
    add64_0(at_9 + 2U, _S722, (&kernelContext_110)->params_0->scale_s_0, &kernelContext_110);
    float _S723 = d_19.y;
    float _S724 = m_2 * _S723;
    add64_0(at_9 + 4U, _S724, (&kernelContext_110)->params_0->scale_s_0, &kernelContext_110);
    float _S725 = d_19.z;
    add64_0(at_9 + 6U, m_2 * _S725, (&kernelContext_110)->params_0->scale_s_0, &kernelContext_110);
    add64_0(at_9 + 8U, _S718.x + m_2 * (dd_0 - _S721 * _S721), (&kernelContext_110)->params_0->scale_j_0, &kernelContext_110);
    add64_0(at_9 + 10U, _S718.y + m_2 * (dd_0 - _S723 * _S723), (&kernelContext_110)->params_0->scale_j_0, &kernelContext_110);
    add64_0(at_9 + 12U, _S718.z + m_2 * (dd_0 - _S725 * _S725), (&kernelContext_110)->params_0->scale_j_0, &kernelContext_110);
    add64_0(at_9 + 14U, _S718.w - _S722 * _S723, (&kernelContext_110)->params_0->scale_j_0, &kernelContext_110);
    add64_0(at_9 + 16U, _S719.x - _S722 * _S725, (&kernelContext_110)->params_0->scale_j_0, &kernelContext_110);
    add64_0(at_9 + 18U, _S719.y - _S724 * _S725, (&kernelContext_110)->params_0->scale_j_0, &kernelContext_110);
    return;
}

bool is_root_0(uint c_9, KernelContext_0 thread* kernelContext_111)
{
    bool _S726 = live_0(c_9, kernelContext_111);
    bool _S727;
    if(_S726)
    {
        uint _S728 = body_of_0(c_9, kernelContext_111);
        bool _S729 = dirty_0(_S728, kernelContext_111);
        _S727 = _S729;
    }
    else
    {
        _S727 = false;
    }
    if(_S727)
    {
        uint _S730 = w_label_0(kernelContext_111);
        _S727 = (*(kernelContext_111->work_0+(_S730 + c_9))) == c_9;
    }
    else
    {
        _S727 = false;
    }
    return _S727;
}

[[kernel]] void fr_best_count(uint3 id_13 [[thread_position_in_grid]], FractureParams_0 constant* params_14 [[buffer(0)]], atomic<uint> device* atom_14 [[buffer(5)]], uint device* work_14 [[buffer(4)]], uint device* sort_14 [[buffer(11)]], packed_float4 device* loads_14 [[buffer(12)]], packed_float4 device* frames_14 [[buffer(6)]], packed_float4 device* bodies_14 [[buffer(7)]], packed_float4 device* chunks_14 [[buffer(1)]], Record_natural_0 device* manifolds_14 [[buffer(10)]], packed_uint4 device* bonds_14 [[buffer(2)]], uint device* args_14 [[buffer(13)]], uint device* info_14 [[buffer(15)]], ScanParams_0 constant* scan_14 [[buffer(14)]], packed_float4 device* parts_14 [[buffer(3)]], packed_float4 device* colliders_14 [[buffer(8)]], packed_uint4 device* collider_info_14 [[buffer(9)]], packed_float4 device* view_chunks_14 [[buffer(17)]], ViewParams_0 constant* view_14 [[buffer(16)]], packed_float4 device* objects_14 [[buffer(18)]], uint device* shot_bodies_14 [[buffer(20)]], float device* lines_14 [[buffer(19)]], packed_float4 device* geometry_14 [[buffer(21)]], packed_float4 device* shots_14 [[buffer(22)]], packed_float4 device* lp_14 [[buffer(24)]], packed_float4 device* ext_15 [[buffer(23)]], packed_float4 device* engine_contacts_14 [[buffer(25)]], CrushParams_0 constant* crush_14 [[buffer(28)]], packed_float4 device* crush_rw_14 [[buffer(27)]], packed_float4 device* crush_tab_14 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_112;
    (&kernelContext_112)->params_0 = params_14;
    (&kernelContext_112)->atom_0 = atom_14;
    (&kernelContext_112)->work_0 = work_14;
    (&kernelContext_112)->sort_0 = sort_14;
    (&kernelContext_112)->loads_0 = loads_14;
    (&kernelContext_112)->frames_0 = frames_14;
    (&kernelContext_112)->bodies_0 = bodies_14;
    (&kernelContext_112)->chunks_0 = chunks_14;
    (&kernelContext_112)->manifolds_0 = manifolds_14;
    (&kernelContext_112)->bonds_0 = bonds_14;
    (&kernelContext_112)->args_0 = args_14;
    (&kernelContext_112)->info_0 = info_14;
    (&kernelContext_112)->scan_0 = scan_14;
    (&kernelContext_112)->parts_0 = parts_14;
    (&kernelContext_112)->colliders_0 = colliders_14;
    (&kernelContext_112)->collider_info_0 = collider_info_14;
    (&kernelContext_112)->view_chunks_0 = view_chunks_14;
    (&kernelContext_112)->view_0 = view_14;
    (&kernelContext_112)->objects_0 = objects_14;
    (&kernelContext_112)->shot_bodies_0 = shot_bodies_14;
    (&kernelContext_112)->lines_0 = lines_14;
    (&kernelContext_112)->geometry_0 = geometry_14;
    (&kernelContext_112)->shots_0 = shots_14;
    (&kernelContext_112)->lp_0 = lp_14;
    (&kernelContext_112)->ext_0 = ext_15;
    (&kernelContext_112)->engine_contacts_0 = engine_contacts_14;
    (&kernelContext_112)->crush_0 = crush_14;
    (&kernelContext_112)->crush_rw_0 = crush_rw_14;
    (&kernelContext_112)->crush_tab_0 = crush_tab_14;
    threadgroup array<uint, int(1024)> g_scan_14;
    (&kernelContext_112)->g_scan_0 = &g_scan_14;
    threadgroup array<float, int(64)> g_il_best_14;
    (&kernelContext_112)->g_il_best_0 = &g_il_best_14;
    threadgroup array<float, int(256)> g_gi_x_14;
    (&kernelContext_112)->g_gi_x_0 = &g_gi_x_14;
    threadgroup array<float, int(256)> g_gi_m_14;
    (&kernelContext_112)->g_gi_m_0 = &g_gi_m_14;
    threadgroup array<uint, int(1280)> g_gi_lo_14;
    (&kernelContext_112)->g_gi_lo_0 = &g_gi_lo_14;
    threadgroup array<uint, int(1280)> g_gi_hi_14;
    (&kernelContext_112)->g_gi_hi_0 = &g_gi_hi_14;
    uint c_10 = id_13.x;
    bool _S731 = is_root_0(c_10, &kernelContext_112);
    if(!_S731)
    {
        return;
    }
    uint _S732 = a_best_count_0(&kernelContext_112);
    uint _S733 = body_of_0(c_10, &kernelContext_112);
    atomic<uint> device* _S734 = (&kernelContext_112)->atom_0+(_S732 + _S733);
    uint _S735 = a_count_0(&kernelContext_112);
    uint _S736 = atomic_load_explicit((&kernelContext_112)->atom_0+(_S735 + c_10), memory_order_relaxed);
    uint _S737 = atomic_fetch_max_explicit(_S734, _S736, memory_order_relaxed);
    return;
}

[[kernel]] void fr_best_root(uint3 id_14 [[thread_position_in_grid]], FractureParams_0 constant* params_15 [[buffer(0)]], atomic<uint> device* atom_15 [[buffer(5)]], uint device* work_15 [[buffer(4)]], uint device* sort_15 [[buffer(11)]], packed_float4 device* loads_15 [[buffer(12)]], packed_float4 device* frames_15 [[buffer(6)]], packed_float4 device* bodies_15 [[buffer(7)]], packed_float4 device* chunks_15 [[buffer(1)]], Record_natural_0 device* manifolds_15 [[buffer(10)]], packed_uint4 device* bonds_15 [[buffer(2)]], uint device* args_15 [[buffer(13)]], uint device* info_15 [[buffer(15)]], ScanParams_0 constant* scan_15 [[buffer(14)]], packed_float4 device* parts_15 [[buffer(3)]], packed_float4 device* colliders_15 [[buffer(8)]], packed_uint4 device* collider_info_15 [[buffer(9)]], packed_float4 device* view_chunks_15 [[buffer(17)]], ViewParams_0 constant* view_15 [[buffer(16)]], packed_float4 device* objects_15 [[buffer(18)]], uint device* shot_bodies_15 [[buffer(20)]], float device* lines_15 [[buffer(19)]], packed_float4 device* geometry_15 [[buffer(21)]], packed_float4 device* shots_15 [[buffer(22)]], packed_float4 device* lp_15 [[buffer(24)]], packed_float4 device* ext_16 [[buffer(23)]], packed_float4 device* engine_contacts_15 [[buffer(25)]], CrushParams_0 constant* crush_15 [[buffer(28)]], packed_float4 device* crush_rw_15 [[buffer(27)]], packed_float4 device* crush_tab_15 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_113;
    (&kernelContext_113)->params_0 = params_15;
    (&kernelContext_113)->atom_0 = atom_15;
    (&kernelContext_113)->work_0 = work_15;
    (&kernelContext_113)->sort_0 = sort_15;
    (&kernelContext_113)->loads_0 = loads_15;
    (&kernelContext_113)->frames_0 = frames_15;
    (&kernelContext_113)->bodies_0 = bodies_15;
    (&kernelContext_113)->chunks_0 = chunks_15;
    (&kernelContext_113)->manifolds_0 = manifolds_15;
    (&kernelContext_113)->bonds_0 = bonds_15;
    (&kernelContext_113)->args_0 = args_15;
    (&kernelContext_113)->info_0 = info_15;
    (&kernelContext_113)->scan_0 = scan_15;
    (&kernelContext_113)->parts_0 = parts_15;
    (&kernelContext_113)->colliders_0 = colliders_15;
    (&kernelContext_113)->collider_info_0 = collider_info_15;
    (&kernelContext_113)->view_chunks_0 = view_chunks_15;
    (&kernelContext_113)->view_0 = view_15;
    (&kernelContext_113)->objects_0 = objects_15;
    (&kernelContext_113)->shot_bodies_0 = shot_bodies_15;
    (&kernelContext_113)->lines_0 = lines_15;
    (&kernelContext_113)->geometry_0 = geometry_15;
    (&kernelContext_113)->shots_0 = shots_15;
    (&kernelContext_113)->lp_0 = lp_15;
    (&kernelContext_113)->ext_0 = ext_16;
    (&kernelContext_113)->engine_contacts_0 = engine_contacts_15;
    (&kernelContext_113)->crush_0 = crush_15;
    (&kernelContext_113)->crush_rw_0 = crush_rw_15;
    (&kernelContext_113)->crush_tab_0 = crush_tab_15;
    threadgroup array<uint, int(1024)> g_scan_15;
    (&kernelContext_113)->g_scan_0 = &g_scan_15;
    threadgroup array<float, int(64)> g_il_best_15;
    (&kernelContext_113)->g_il_best_0 = &g_il_best_15;
    threadgroup array<float, int(256)> g_gi_x_15;
    (&kernelContext_113)->g_gi_x_0 = &g_gi_x_15;
    threadgroup array<float, int(256)> g_gi_m_15;
    (&kernelContext_113)->g_gi_m_0 = &g_gi_m_15;
    threadgroup array<uint, int(1280)> g_gi_lo_15;
    (&kernelContext_113)->g_gi_lo_0 = &g_gi_lo_15;
    threadgroup array<uint, int(1280)> g_gi_hi_15;
    (&kernelContext_113)->g_gi_hi_0 = &g_gi_hi_15;
    uint c_11 = id_14.x;
    bool _S738 = is_root_0(c_11, &kernelContext_113);
    if(!_S738)
    {
        return;
    }
    uint _S739 = body_of_0(c_11, &kernelContext_113);
    uint _S740 = a_count_0(&kernelContext_113);
    uint _S741 = atomic_load_explicit((&kernelContext_113)->atom_0+(_S740 + c_11), memory_order_relaxed);
    uint _S742 = a_best_count_0(&kernelContext_113);
    uint _S743 = atomic_load_explicit((&kernelContext_113)->atom_0+(_S742 + _S739), memory_order_relaxed);
    if(_S741 == _S743)
    {
        uint _S744 = a_best_root_0(&kernelContext_113);
        uint _S745 = atomic_fetch_min_explicit((&kernelContext_113)->atom_0+(_S744 + _S739), c_11, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_mark(uint3 id_15 [[thread_position_in_grid]], FractureParams_0 constant* params_16 [[buffer(0)]], atomic<uint> device* atom_16 [[buffer(5)]], uint device* work_16 [[buffer(4)]], uint device* sort_16 [[buffer(11)]], packed_float4 device* loads_16 [[buffer(12)]], packed_float4 device* frames_16 [[buffer(6)]], packed_float4 device* bodies_16 [[buffer(7)]], packed_float4 device* chunks_16 [[buffer(1)]], Record_natural_0 device* manifolds_16 [[buffer(10)]], packed_uint4 device* bonds_16 [[buffer(2)]], uint device* args_16 [[buffer(13)]], uint device* info_16 [[buffer(15)]], ScanParams_0 constant* scan_16 [[buffer(14)]], packed_float4 device* parts_16 [[buffer(3)]], packed_float4 device* colliders_16 [[buffer(8)]], packed_uint4 device* collider_info_16 [[buffer(9)]], packed_float4 device* view_chunks_16 [[buffer(17)]], ViewParams_0 constant* view_16 [[buffer(16)]], packed_float4 device* objects_16 [[buffer(18)]], uint device* shot_bodies_16 [[buffer(20)]], float device* lines_16 [[buffer(19)]], packed_float4 device* geometry_16 [[buffer(21)]], packed_float4 device* shots_16 [[buffer(22)]], packed_float4 device* lp_16 [[buffer(24)]], packed_float4 device* ext_17 [[buffer(23)]], packed_float4 device* engine_contacts_16 [[buffer(25)]], CrushParams_0 constant* crush_16 [[buffer(28)]], packed_float4 device* crush_rw_16 [[buffer(27)]], packed_float4 device* crush_tab_16 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_114;
    (&kernelContext_114)->params_0 = params_16;
    (&kernelContext_114)->atom_0 = atom_16;
    (&kernelContext_114)->work_0 = work_16;
    (&kernelContext_114)->sort_0 = sort_16;
    (&kernelContext_114)->loads_0 = loads_16;
    (&kernelContext_114)->frames_0 = frames_16;
    (&kernelContext_114)->bodies_0 = bodies_16;
    (&kernelContext_114)->chunks_0 = chunks_16;
    (&kernelContext_114)->manifolds_0 = manifolds_16;
    (&kernelContext_114)->bonds_0 = bonds_16;
    (&kernelContext_114)->args_0 = args_16;
    (&kernelContext_114)->info_0 = info_16;
    (&kernelContext_114)->scan_0 = scan_16;
    (&kernelContext_114)->parts_0 = parts_16;
    (&kernelContext_114)->colliders_0 = colliders_16;
    (&kernelContext_114)->collider_info_0 = collider_info_16;
    (&kernelContext_114)->view_chunks_0 = view_chunks_16;
    (&kernelContext_114)->view_0 = view_16;
    (&kernelContext_114)->objects_0 = objects_16;
    (&kernelContext_114)->shot_bodies_0 = shot_bodies_16;
    (&kernelContext_114)->lines_0 = lines_16;
    (&kernelContext_114)->geometry_0 = geometry_16;
    (&kernelContext_114)->shots_0 = shots_16;
    (&kernelContext_114)->lp_0 = lp_16;
    (&kernelContext_114)->ext_0 = ext_17;
    (&kernelContext_114)->engine_contacts_0 = engine_contacts_16;
    (&kernelContext_114)->crush_0 = crush_16;
    (&kernelContext_114)->crush_rw_0 = crush_rw_16;
    (&kernelContext_114)->crush_tab_0 = crush_tab_16;
    threadgroup array<uint, int(1024)> g_scan_16;
    (&kernelContext_114)->g_scan_0 = &g_scan_16;
    threadgroup array<float, int(64)> g_il_best_16;
    (&kernelContext_114)->g_il_best_0 = &g_il_best_16;
    threadgroup array<float, int(256)> g_gi_x_16;
    (&kernelContext_114)->g_gi_x_0 = &g_gi_x_16;
    threadgroup array<float, int(256)> g_gi_m_16;
    (&kernelContext_114)->g_gi_m_0 = &g_gi_m_16;
    threadgroup array<uint, int(1280)> g_gi_lo_16;
    (&kernelContext_114)->g_gi_lo_0 = &g_gi_lo_16;
    threadgroup array<uint, int(1280)> g_gi_hi_16;
    (&kernelContext_114)->g_gi_hi_0 = &g_gi_hi_16;
    uint c_12 = id_15.x;
    if(c_12 >= (params_16->chunk_used_0))
    {
        return;
    }
    uint _S746 = w_new_0(&kernelContext_114);
    uint device* _S747 = (&kernelContext_114)->work_0+(_S746 + c_12);
    bool _S748 = is_root_0(c_12, &kernelContext_114);
    bool _S749;
    if(_S748)
    {
        uint _S750 = a_best_root_0(&kernelContext_114);
        uint _S751 = body_of_0(c_12, &kernelContext_114);
        uint _S752 = atomic_load_explicit((&kernelContext_114)->atom_0+(_S750 + _S751), memory_order_relaxed);
        _S749 = _S752 != c_12;
    }
    else
    {
        _S749 = false;
    }
    uint _S753;
    if(_S749)
    {
        _S753 = 1U;
    }
    else
    {
        _S753 = 0U;
    }
    *_S747 = _S753;
    return;
}

[[kernel]] void fr_scan_blocks(uint3 group_0 [[threadgroup_position_in_grid]], uint3 thread_2 [[thread_position_in_threadgroup]], FractureParams_0 constant* params_17 [[buffer(0)]], atomic<uint> device* atom_17 [[buffer(5)]], uint device* work_17 [[buffer(4)]], uint device* sort_17 [[buffer(11)]], packed_float4 device* loads_17 [[buffer(12)]], packed_float4 device* frames_17 [[buffer(6)]], packed_float4 device* bodies_17 [[buffer(7)]], packed_float4 device* chunks_17 [[buffer(1)]], Record_natural_0 device* manifolds_17 [[buffer(10)]], packed_uint4 device* bonds_17 [[buffer(2)]], uint device* args_17 [[buffer(13)]], uint device* info_17 [[buffer(15)]], ScanParams_0 constant* scan_17 [[buffer(14)]], packed_float4 device* parts_17 [[buffer(3)]], packed_float4 device* colliders_17 [[buffer(8)]], packed_uint4 device* collider_info_17 [[buffer(9)]], packed_float4 device* view_chunks_17 [[buffer(17)]], ViewParams_0 constant* view_17 [[buffer(16)]], packed_float4 device* objects_17 [[buffer(18)]], uint device* shot_bodies_17 [[buffer(20)]], float device* lines_17 [[buffer(19)]], packed_float4 device* geometry_17 [[buffer(21)]], packed_float4 device* shots_17 [[buffer(22)]], packed_float4 device* lp_17 [[buffer(24)]], packed_float4 device* ext_18 [[buffer(23)]], packed_float4 device* engine_contacts_17 [[buffer(25)]], CrushParams_0 constant* crush_17 [[buffer(28)]], packed_float4 device* crush_rw_17 [[buffer(27)]], packed_float4 device* crush_tab_17 [[buffer(26)]])
{
    uint step_4;
    uint add_0;
    thread KernelContext_0 kernelContext_115;
    (&kernelContext_115)->params_0 = params_17;
    (&kernelContext_115)->atom_0 = atom_17;
    (&kernelContext_115)->work_0 = work_17;
    (&kernelContext_115)->sort_0 = sort_17;
    (&kernelContext_115)->loads_0 = loads_17;
    (&kernelContext_115)->frames_0 = frames_17;
    (&kernelContext_115)->bodies_0 = bodies_17;
    (&kernelContext_115)->chunks_0 = chunks_17;
    (&kernelContext_115)->manifolds_0 = manifolds_17;
    (&kernelContext_115)->bonds_0 = bonds_17;
    (&kernelContext_115)->args_0 = args_17;
    (&kernelContext_115)->info_0 = info_17;
    (&kernelContext_115)->scan_0 = scan_17;
    (&kernelContext_115)->parts_0 = parts_17;
    (&kernelContext_115)->colliders_0 = colliders_17;
    (&kernelContext_115)->collider_info_0 = collider_info_17;
    (&kernelContext_115)->view_chunks_0 = view_chunks_17;
    (&kernelContext_115)->view_0 = view_17;
    (&kernelContext_115)->objects_0 = objects_17;
    (&kernelContext_115)->shot_bodies_0 = shot_bodies_17;
    (&kernelContext_115)->lines_0 = lines_17;
    (&kernelContext_115)->geometry_0 = geometry_17;
    (&kernelContext_115)->shots_0 = shots_17;
    (&kernelContext_115)->lp_0 = lp_17;
    (&kernelContext_115)->ext_0 = ext_18;
    (&kernelContext_115)->engine_contacts_0 = engine_contacts_17;
    (&kernelContext_115)->crush_0 = crush_17;
    (&kernelContext_115)->crush_rw_0 = crush_rw_17;
    (&kernelContext_115)->crush_tab_0 = crush_tab_17;
    threadgroup array<uint, int(1024)> g_scan_17;
    (&kernelContext_115)->g_scan_0 = &g_scan_17;
    threadgroup array<float, int(64)> g_il_best_17;
    (&kernelContext_115)->g_il_best_0 = &g_il_best_17;
    threadgroup array<float, int(256)> g_gi_x_17;
    (&kernelContext_115)->g_gi_x_0 = &g_gi_x_17;
    threadgroup array<float, int(256)> g_gi_m_17;
    (&kernelContext_115)->g_gi_m_0 = &g_gi_m_17;
    threadgroup array<uint, int(1280)> g_gi_lo_17;
    (&kernelContext_115)->g_gi_lo_0 = &g_gi_lo_17;
    threadgroup array<uint, int(1280)> g_gi_hi_17;
    (&kernelContext_115)->g_gi_hi_0 = &g_gi_hi_17;
    uint t_8 = thread_2.x;
    uint _S754 = group_0.x;
    uint _S755 = 1024U * _S754 + 4U * t_8;
    thread array<uint, int(4)> v_12;
    uint j_6 = 0U;
    uint sum_2 = 0U;
    for(;;)
    {
        if(j_6 < 4U)
        {
        }
        else
        {
            break;
        }
        if((_S755 + j_6) < ((&kernelContext_115)->scan_0->n_0))
        {
            step_4 = *((&kernelContext_115)->work_0+((&kernelContext_115)->scan_0->in_base_0 + _S755 + j_6));
        }
        else
        {
            step_4 = 0U;
        }
        v_12[j_6] = step_4;
        uint sum_3 = sum_2 + step_4;
        j_6 = j_6 + 1U;
        sum_2 = sum_3;
    }
    (*(&kernelContext_115)->g_scan_0)[t_8] = sum_2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    step_4 = 1U;
    for(;;)
    {
        if(step_4 < 256U)
        {
        }
        else
        {
            break;
        }
        if(t_8 >= step_4)
        {
            add_0 = (*(&kernelContext_115)->g_scan_0)[t_8 - step_4];
        }
        else
        {
            add_0 = 0U;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        (*(&kernelContext_115)->g_scan_0)[t_8] = (*(&kernelContext_115)->g_scan_0)[t_8] + add_0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        step_4 = step_4 << 1U;
    }
    uint _S756 = (*(&kernelContext_115)->g_scan_0)[t_8] - sum_2;
    j_6 = 0U;
    add_0 = _S756;
    for(;;)
    {
        if(j_6 < 4U)
        {
        }
        else
        {
            break;
        }
        if((_S755 + j_6) < ((&kernelContext_115)->scan_0->n_0))
        {
            *((&kernelContext_115)->work_0+((&kernelContext_115)->scan_0->out_base_0 + _S755 + j_6)) = add_0;
        }
        uint run_1 = add_0 + v_12[j_6];
        j_6 = j_6 + 1U;
        add_0 = run_1;
    }
    if(t_8 == 255U)
    {
        *((&kernelContext_115)->work_0+((&kernelContext_115)->scan_0->block_base_0 + _S754)) = (*(&kernelContext_115)->g_scan_0)[int(255)];
    }
    return;
}

[[kernel]] void fr_scan_top(uint3 thread_3 [[thread_position_in_threadgroup]], FractureParams_0 constant* params_18 [[buffer(0)]], atomic<uint> device* atom_18 [[buffer(5)]], uint device* work_18 [[buffer(4)]], uint device* sort_18 [[buffer(11)]], packed_float4 device* loads_18 [[buffer(12)]], packed_float4 device* frames_18 [[buffer(6)]], packed_float4 device* bodies_18 [[buffer(7)]], packed_float4 device* chunks_18 [[buffer(1)]], Record_natural_0 device* manifolds_18 [[buffer(10)]], packed_uint4 device* bonds_18 [[buffer(2)]], uint device* args_18 [[buffer(13)]], uint device* info_18 [[buffer(15)]], ScanParams_0 constant* scan_18 [[buffer(14)]], packed_float4 device* parts_18 [[buffer(3)]], packed_float4 device* colliders_18 [[buffer(8)]], packed_uint4 device* collider_info_18 [[buffer(9)]], packed_float4 device* view_chunks_18 [[buffer(17)]], ViewParams_0 constant* view_18 [[buffer(16)]], packed_float4 device* objects_18 [[buffer(18)]], uint device* shot_bodies_18 [[buffer(20)]], float device* lines_18 [[buffer(19)]], packed_float4 device* geometry_18 [[buffer(21)]], packed_float4 device* shots_18 [[buffer(22)]], packed_float4 device* lp_18 [[buffer(24)]], packed_float4 device* ext_19 [[buffer(23)]], packed_float4 device* engine_contacts_18 [[buffer(25)]], CrushParams_0 constant* crush_18 [[buffer(28)]], packed_float4 device* crush_rw_18 [[buffer(27)]], packed_float4 device* crush_tab_18 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_116;
    (&kernelContext_116)->params_0 = params_18;
    (&kernelContext_116)->atom_0 = atom_18;
    (&kernelContext_116)->work_0 = work_18;
    (&kernelContext_116)->sort_0 = sort_18;
    (&kernelContext_116)->loads_0 = loads_18;
    (&kernelContext_116)->frames_0 = frames_18;
    (&kernelContext_116)->bodies_0 = bodies_18;
    (&kernelContext_116)->chunks_0 = chunks_18;
    (&kernelContext_116)->manifolds_0 = manifolds_18;
    (&kernelContext_116)->bonds_0 = bonds_18;
    (&kernelContext_116)->args_0 = args_18;
    (&kernelContext_116)->info_0 = info_18;
    (&kernelContext_116)->scan_0 = scan_18;
    (&kernelContext_116)->parts_0 = parts_18;
    (&kernelContext_116)->colliders_0 = colliders_18;
    (&kernelContext_116)->collider_info_0 = collider_info_18;
    (&kernelContext_116)->view_chunks_0 = view_chunks_18;
    (&kernelContext_116)->view_0 = view_18;
    (&kernelContext_116)->objects_0 = objects_18;
    (&kernelContext_116)->shot_bodies_0 = shot_bodies_18;
    (&kernelContext_116)->lines_0 = lines_18;
    (&kernelContext_116)->geometry_0 = geometry_18;
    (&kernelContext_116)->shots_0 = shots_18;
    (&kernelContext_116)->lp_0 = lp_18;
    (&kernelContext_116)->ext_0 = ext_19;
    (&kernelContext_116)->engine_contacts_0 = engine_contacts_18;
    (&kernelContext_116)->crush_0 = crush_18;
    (&kernelContext_116)->crush_rw_0 = crush_rw_18;
    (&kernelContext_116)->crush_tab_0 = crush_tab_18;
    threadgroup array<uint, int(1024)> g_scan_18;
    (&kernelContext_116)->g_scan_0 = &g_scan_18;
    threadgroup array<float, int(64)> g_il_best_18;
    (&kernelContext_116)->g_il_best_0 = &g_il_best_18;
    threadgroup array<float, int(256)> g_gi_x_18;
    (&kernelContext_116)->g_gi_x_0 = &g_gi_x_18;
    threadgroup array<float, int(256)> g_gi_m_18;
    (&kernelContext_116)->g_gi_m_0 = &g_gi_m_18;
    threadgroup array<uint, int(1280)> g_gi_lo_18;
    (&kernelContext_116)->g_gi_lo_0 = &g_gi_lo_18;
    threadgroup array<uint, int(1280)> g_gi_hi_18;
    (&kernelContext_116)->g_gi_hi_0 = &g_gi_hi_18;
    uint t_9 = thread_3.x;
    uint blocks_0 = (scan_18->n_0 + 1023U) / 1024U;
    bool _S757 = t_9 < blocks_0;
    uint v_13;
    if(_S757)
    {
        v_13 = *((&kernelContext_116)->work_0+((&kernelContext_116)->scan_0->block_base_0 + t_9));
    }
    else
    {
        v_13 = 0U;
    }
    (*(&kernelContext_116)->g_scan_0)[t_9] = v_13;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint step_5 = 1U;
    for(;;)
    {
        if(step_5 < 1024U)
        {
        }
        else
        {
            break;
        }
        uint add_1;
        if(t_9 >= step_5)
        {
            add_1 = (*(&kernelContext_116)->g_scan_0)[t_9 - step_5];
        }
        else
        {
            add_1 = 0U;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        (*(&kernelContext_116)->g_scan_0)[t_9] = (*(&kernelContext_116)->g_scan_0)[t_9] + add_1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        step_5 = step_5 << 1U;
    }
    if(_S757)
    {
        *((&kernelContext_116)->work_0+((&kernelContext_116)->scan_0->block_base_0 + t_9)) = (*(&kernelContext_116)->g_scan_0)[t_9] - v_13;
    }
    if(t_9 == 1023U)
    {
        *((&kernelContext_116)->work_0+((&kernelContext_116)->scan_0->block_base_0 + blocks_0)) = (*(&kernelContext_116)->g_scan_0)[int(1023)];
    }
    return;
}

[[kernel]] void fr_scan_add(uint3 id_16 [[thread_position_in_grid]], FractureParams_0 constant* params_19 [[buffer(0)]], atomic<uint> device* atom_19 [[buffer(5)]], uint device* work_19 [[buffer(4)]], uint device* sort_19 [[buffer(11)]], packed_float4 device* loads_19 [[buffer(12)]], packed_float4 device* frames_19 [[buffer(6)]], packed_float4 device* bodies_19 [[buffer(7)]], packed_float4 device* chunks_19 [[buffer(1)]], Record_natural_0 device* manifolds_19 [[buffer(10)]], packed_uint4 device* bonds_19 [[buffer(2)]], uint device* args_19 [[buffer(13)]], uint device* info_19 [[buffer(15)]], ScanParams_0 constant* scan_19 [[buffer(14)]], packed_float4 device* parts_19 [[buffer(3)]], packed_float4 device* colliders_19 [[buffer(8)]], packed_uint4 device* collider_info_19 [[buffer(9)]], packed_float4 device* view_chunks_19 [[buffer(17)]], ViewParams_0 constant* view_19 [[buffer(16)]], packed_float4 device* objects_19 [[buffer(18)]], uint device* shot_bodies_19 [[buffer(20)]], float device* lines_19 [[buffer(19)]], packed_float4 device* geometry_19 [[buffer(21)]], packed_float4 device* shots_19 [[buffer(22)]], packed_float4 device* lp_19 [[buffer(24)]], packed_float4 device* ext_20 [[buffer(23)]], packed_float4 device* engine_contacts_19 [[buffer(25)]], CrushParams_0 constant* crush_19 [[buffer(28)]], packed_float4 device* crush_rw_19 [[buffer(27)]], packed_float4 device* crush_tab_19 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_117;
    (&kernelContext_117)->params_0 = params_19;
    (&kernelContext_117)->atom_0 = atom_19;
    (&kernelContext_117)->work_0 = work_19;
    (&kernelContext_117)->sort_0 = sort_19;
    (&kernelContext_117)->loads_0 = loads_19;
    (&kernelContext_117)->frames_0 = frames_19;
    (&kernelContext_117)->bodies_0 = bodies_19;
    (&kernelContext_117)->chunks_0 = chunks_19;
    (&kernelContext_117)->manifolds_0 = manifolds_19;
    (&kernelContext_117)->bonds_0 = bonds_19;
    (&kernelContext_117)->args_0 = args_19;
    (&kernelContext_117)->info_0 = info_19;
    (&kernelContext_117)->scan_0 = scan_19;
    (&kernelContext_117)->parts_0 = parts_19;
    (&kernelContext_117)->colliders_0 = colliders_19;
    (&kernelContext_117)->collider_info_0 = collider_info_19;
    (&kernelContext_117)->view_chunks_0 = view_chunks_19;
    (&kernelContext_117)->view_0 = view_19;
    (&kernelContext_117)->objects_0 = objects_19;
    (&kernelContext_117)->shot_bodies_0 = shot_bodies_19;
    (&kernelContext_117)->lines_0 = lines_19;
    (&kernelContext_117)->geometry_0 = geometry_19;
    (&kernelContext_117)->shots_0 = shots_19;
    (&kernelContext_117)->lp_0 = lp_19;
    (&kernelContext_117)->ext_0 = ext_20;
    (&kernelContext_117)->engine_contacts_0 = engine_contacts_19;
    (&kernelContext_117)->crush_0 = crush_19;
    (&kernelContext_117)->crush_rw_0 = crush_rw_19;
    (&kernelContext_117)->crush_tab_0 = crush_tab_19;
    threadgroup array<uint, int(1024)> g_scan_19;
    (&kernelContext_117)->g_scan_0 = &g_scan_19;
    threadgroup array<float, int(64)> g_il_best_19;
    (&kernelContext_117)->g_il_best_0 = &g_il_best_19;
    threadgroup array<float, int(256)> g_gi_x_19;
    (&kernelContext_117)->g_gi_x_0 = &g_gi_x_19;
    threadgroup array<float, int(256)> g_gi_m_19;
    (&kernelContext_117)->g_gi_m_0 = &g_gi_m_19;
    threadgroup array<uint, int(1280)> g_gi_lo_19;
    (&kernelContext_117)->g_gi_lo_0 = &g_gi_lo_19;
    threadgroup array<uint, int(1280)> g_gi_hi_19;
    (&kernelContext_117)->g_gi_hi_0 = &g_gi_hi_19;
    uint i_11 = id_16.x;
    if(i_11 >= (scan_19->n_0))
    {
        return;
    }
    uint device* _S758 = (&kernelContext_117)->work_0+((&kernelContext_117)->scan_0->out_base_0 + i_11);
    *_S758 = *_S758 + *((&kernelContext_117)->work_0+((&kernelContext_117)->scan_0->block_base_0 + i_11 / 1024U));
    return;
}

[[kernel]] void fr_freelist(uint3 id_17 [[thread_position_in_grid]], FractureParams_0 constant* params_20 [[buffer(0)]], atomic<uint> device* atom_20 [[buffer(5)]], uint device* work_20 [[buffer(4)]], uint device* sort_20 [[buffer(11)]], packed_float4 device* loads_20 [[buffer(12)]], packed_float4 device* frames_20 [[buffer(6)]], packed_float4 device* bodies_20 [[buffer(7)]], packed_float4 device* chunks_20 [[buffer(1)]], Record_natural_0 device* manifolds_20 [[buffer(10)]], packed_uint4 device* bonds_20 [[buffer(2)]], uint device* args_20 [[buffer(13)]], uint device* info_20 [[buffer(15)]], ScanParams_0 constant* scan_20 [[buffer(14)]], packed_float4 device* parts_20 [[buffer(3)]], packed_float4 device* colliders_20 [[buffer(8)]], packed_uint4 device* collider_info_20 [[buffer(9)]], packed_float4 device* view_chunks_20 [[buffer(17)]], ViewParams_0 constant* view_20 [[buffer(16)]], packed_float4 device* objects_20 [[buffer(18)]], uint device* shot_bodies_20 [[buffer(20)]], float device* lines_20 [[buffer(19)]], packed_float4 device* geometry_20 [[buffer(21)]], packed_float4 device* shots_20 [[buffer(22)]], packed_float4 device* lp_20 [[buffer(24)]], packed_float4 device* ext_21 [[buffer(23)]], packed_float4 device* engine_contacts_20 [[buffer(25)]], CrushParams_0 constant* crush_20 [[buffer(28)]], packed_float4 device* crush_rw_20 [[buffer(27)]], packed_float4 device* crush_tab_20 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_118;
    (&kernelContext_118)->params_0 = params_20;
    (&kernelContext_118)->atom_0 = atom_20;
    (&kernelContext_118)->work_0 = work_20;
    (&kernelContext_118)->sort_0 = sort_20;
    (&kernelContext_118)->loads_0 = loads_20;
    (&kernelContext_118)->frames_0 = frames_20;
    (&kernelContext_118)->bodies_0 = bodies_20;
    (&kernelContext_118)->chunks_0 = chunks_20;
    (&kernelContext_118)->manifolds_0 = manifolds_20;
    (&kernelContext_118)->bonds_0 = bonds_20;
    (&kernelContext_118)->args_0 = args_20;
    (&kernelContext_118)->info_0 = info_20;
    (&kernelContext_118)->scan_0 = scan_20;
    (&kernelContext_118)->parts_0 = parts_20;
    (&kernelContext_118)->colliders_0 = colliders_20;
    (&kernelContext_118)->collider_info_0 = collider_info_20;
    (&kernelContext_118)->view_chunks_0 = view_chunks_20;
    (&kernelContext_118)->view_0 = view_20;
    (&kernelContext_118)->objects_0 = objects_20;
    (&kernelContext_118)->shot_bodies_0 = shot_bodies_20;
    (&kernelContext_118)->lines_0 = lines_20;
    (&kernelContext_118)->geometry_0 = geometry_20;
    (&kernelContext_118)->shots_0 = shots_20;
    (&kernelContext_118)->lp_0 = lp_20;
    (&kernelContext_118)->ext_0 = ext_21;
    (&kernelContext_118)->engine_contacts_0 = engine_contacts_20;
    (&kernelContext_118)->crush_0 = crush_20;
    (&kernelContext_118)->crush_rw_0 = crush_rw_20;
    (&kernelContext_118)->crush_tab_0 = crush_tab_20;
    threadgroup array<uint, int(1024)> g_scan_20;
    (&kernelContext_118)->g_scan_0 = &g_scan_20;
    threadgroup array<float, int(64)> g_il_best_20;
    (&kernelContext_118)->g_il_best_0 = &g_il_best_20;
    threadgroup array<float, int(256)> g_gi_x_20;
    (&kernelContext_118)->g_gi_x_0 = &g_gi_x_20;
    threadgroup array<float, int(256)> g_gi_m_20;
    (&kernelContext_118)->g_gi_m_0 = &g_gi_m_20;
    threadgroup array<uint, int(1280)> g_gi_lo_20;
    (&kernelContext_118)->g_gi_lo_0 = &g_gi_lo_20;
    threadgroup array<uint, int(1280)> g_gi_hi_20;
    (&kernelContext_118)->g_gi_hi_0 = &g_gi_hi_20;
    uint s_8 = id_17.x;
    bool _S759;
    if(s_8 >= (params_20->body_count_0))
    {
        _S759 = true;
    }
    else
    {
        uint _S760 = w_free_0(&kernelContext_118);
        _S759 = (*((&kernelContext_118)->work_0+(_S760 + s_8))) == 0U;
    }
    if(_S759)
    {
        return;
    }
    uint _S761 = w_free_list_0(&kernelContext_118);
    uint _S762 = w_free_rank_0(&kernelContext_118);
    *((&kernelContext_118)->work_0+(_S761 + *((&kernelContext_118)->work_0+(_S762 + s_8)))) = s_8;
    return;
}

uint scan_new_blocks_0(KernelContext_0 thread* kernelContext_119)
{
    uint _S763 = w_free_list_0(kernelContext_119);
    return _S763 + kernelContext_119->params_0->body_count_0;
}

uint scan_new_blocks_1(KernelContext_0 thread* kernelContext_120)
{
    uint _S764 = w_free_list_0(kernelContext_120);
    return _S764 + kernelContext_120->params_0->body_count_0;
}

uint scan_free_blocks_0(KernelContext_0 thread* kernelContext_121)
{
    uint _S765 = scan_new_blocks_1(kernelContext_121);
    return _S765 + 1025U;
}

uint free_total_0(KernelContext_0 thread* kernelContext_122)
{
    uint blocks_1 = (kernelContext_122->params_0->body_count_0 + 1023U) / 1024U;
    uint _S766 = scan_free_blocks_0(kernelContext_122);
    return *(kernelContext_122->work_0+(_S766 + blocks_1));
}

[[kernel]] void fr_assign(uint3 id_18 [[thread_position_in_grid]], FractureParams_0 constant* params_21 [[buffer(0)]], atomic<uint> device* atom_21 [[buffer(5)]], uint device* work_21 [[buffer(4)]], uint device* sort_21 [[buffer(11)]], packed_float4 device* loads_21 [[buffer(12)]], packed_float4 device* frames_21 [[buffer(6)]], packed_float4 device* bodies_21 [[buffer(7)]], packed_float4 device* chunks_21 [[buffer(1)]], Record_natural_0 device* manifolds_21 [[buffer(10)]], packed_uint4 device* bonds_21 [[buffer(2)]], uint device* args_21 [[buffer(13)]], uint device* info_21 [[buffer(15)]], ScanParams_0 constant* scan_21 [[buffer(14)]], packed_float4 device* parts_21 [[buffer(3)]], packed_float4 device* colliders_21 [[buffer(8)]], packed_uint4 device* collider_info_21 [[buffer(9)]], packed_float4 device* view_chunks_21 [[buffer(17)]], ViewParams_0 constant* view_21 [[buffer(16)]], packed_float4 device* objects_21 [[buffer(18)]], uint device* shot_bodies_21 [[buffer(20)]], float device* lines_21 [[buffer(19)]], packed_float4 device* geometry_21 [[buffer(21)]], packed_float4 device* shots_21 [[buffer(22)]], packed_float4 device* lp_21 [[buffer(24)]], packed_float4 device* ext_22 [[buffer(23)]], packed_float4 device* engine_contacts_21 [[buffer(25)]], CrushParams_0 constant* crush_21 [[buffer(28)]], packed_float4 device* crush_rw_21 [[buffer(27)]], packed_float4 device* crush_tab_21 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_123;
    (&kernelContext_123)->params_0 = params_21;
    (&kernelContext_123)->atom_0 = atom_21;
    (&kernelContext_123)->work_0 = work_21;
    (&kernelContext_123)->sort_0 = sort_21;
    (&kernelContext_123)->loads_0 = loads_21;
    (&kernelContext_123)->frames_0 = frames_21;
    (&kernelContext_123)->bodies_0 = bodies_21;
    (&kernelContext_123)->chunks_0 = chunks_21;
    (&kernelContext_123)->manifolds_0 = manifolds_21;
    (&kernelContext_123)->bonds_0 = bonds_21;
    (&kernelContext_123)->args_0 = args_21;
    (&kernelContext_123)->info_0 = info_21;
    (&kernelContext_123)->scan_0 = scan_21;
    (&kernelContext_123)->parts_0 = parts_21;
    (&kernelContext_123)->colliders_0 = colliders_21;
    (&kernelContext_123)->collider_info_0 = collider_info_21;
    (&kernelContext_123)->view_chunks_0 = view_chunks_21;
    (&kernelContext_123)->view_0 = view_21;
    (&kernelContext_123)->objects_0 = objects_21;
    (&kernelContext_123)->shot_bodies_0 = shot_bodies_21;
    (&kernelContext_123)->lines_0 = lines_21;
    (&kernelContext_123)->geometry_0 = geometry_21;
    (&kernelContext_123)->shots_0 = shots_21;
    (&kernelContext_123)->lp_0 = lp_21;
    (&kernelContext_123)->ext_0 = ext_22;
    (&kernelContext_123)->engine_contacts_0 = engine_contacts_21;
    (&kernelContext_123)->crush_0 = crush_21;
    (&kernelContext_123)->crush_rw_0 = crush_rw_21;
    (&kernelContext_123)->crush_tab_0 = crush_tab_21;
    threadgroup array<uint, int(1024)> g_scan_21;
    (&kernelContext_123)->g_scan_0 = &g_scan_21;
    threadgroup array<float, int(64)> g_il_best_21;
    (&kernelContext_123)->g_il_best_0 = &g_il_best_21;
    threadgroup array<float, int(256)> g_gi_x_21;
    (&kernelContext_123)->g_gi_x_0 = &g_gi_x_21;
    threadgroup array<float, int(256)> g_gi_m_21;
    (&kernelContext_123)->g_gi_m_0 = &g_gi_m_21;
    threadgroup array<uint, int(1280)> g_gi_lo_21;
    (&kernelContext_123)->g_gi_lo_0 = &g_gi_lo_21;
    threadgroup array<uint, int(1280)> g_gi_hi_21;
    (&kernelContext_123)->g_gi_hi_0 = &g_gi_hi_21;
    uint c_13 = id_18.x;
    bool _S767 = is_root_0(c_13, &kernelContext_123);
    if(!_S767)
    {
        return;
    }
    uint _S768 = body_of_0(c_13, &kernelContext_123);
    uint _S769 = a_best_root_0(&kernelContext_123);
    uint _S770 = atomic_load_explicit((&kernelContext_123)->atom_0+(_S769 + _S768), memory_order_relaxed);
    uint slot_1;
    if(_S770 != c_13)
    {
        uint _S771 = w_rank_0(&kernelContext_123);
        uint device* _S772 = (&kernelContext_123)->work_0+(_S771 + c_13);
        uint k_23 = *_S772;
        uint _S773 = free_total_0(&kernelContext_123);
        if((*_S772) < _S773)
        {
            uint _S774 = w_free_list_0(&kernelContext_123);
            uint device* _S775 = (&kernelContext_123)->work_0+(_S774 + k_23);
            uint slot_2 = *_S775;
            uint _S776 = w_free_0(&kernelContext_123);
            *((&kernelContext_123)->work_0+(_S776 + *_S775)) = 0U;
            uint _S777 = a_counters_1(&kernelContext_123);
            uint _S778 = atomic_fetch_add_explicit((&kernelContext_123)->atom_0+(_S777 + 2U), 1U, memory_order_relaxed);
            slot_1 = slot_2;
        }
        else
        {
            uint _S779 = a_counters_1(&kernelContext_123);
            uint _S780 = atomic_fetch_or_explicit((&kernelContext_123)->atom_0+(_S779 + 3U), 1U, memory_order_relaxed);
            slot_1 = _S768;
        }
    }
    else
    {
        slot_1 = _S768;
    }
    uint _S781 = w_slot_0(&kernelContext_123);
    *((&kernelContext_123)->work_0+(_S781 + c_13)) = slot_1;
    return;
}

float read64_1(uint at_10, float scale_2, KernelContext_0 thread* kernelContext_124)
{
    uint _S782 = atomic_load_explicit(kernelContext_124->atom_0+(at_10 + 1U), memory_order_relaxed);
    int hi_3 = (as_type<int>((_S782)));
    uint lo_3 = atomic_load_explicit(kernelContext_124->atom_0+at_10, memory_order_relaxed);
    return (float(hi_3) * 4.294967296e+09f + float(lo_3)) / scale_2;
}

Quat_0 quat_from_columns_0(float3 c0_0, float3 c1_0, float3 c2_0)
{
    float m00_0 = c0_0.x;
    float m01_0 = c0_0.y;
    float m02_0 = c0_0.z;
    float m10_0 = c1_0.x;
    float m11_0 = c1_0.y;
    float m12_0 = c1_0.z;
    float m20_0 = c2_0.x;
    float m21_0 = c2_0.y;
    float m22_0 = c2_0.z;
    thread Quat_0 q_13;
    if(m22_0 <= 0.0f)
    {
        float dif10_0 = m11_0 - m00_0;
        float omm22_0 = 1.0f - m22_0;
        if(dif10_0 <= 0.0f)
        {
            float f_4 = omm22_0 - dif10_0;
            float inv_0 = 0.5f / sqrt(f_4);
            (&q_13)->x_0 = f_4 * inv_0;
            (&q_13)->y_0 = (m01_0 + m10_0) * inv_0;
            (&q_13)->z_0 = (m02_0 + m20_0) * inv_0;
            (&q_13)->w_0 = (m12_0 - m21_0) * inv_0;
        }
        else
        {
            float f_5 = omm22_0 + dif10_0;
            float inv_1 = 0.5f / sqrt(f_5);
            (&q_13)->x_0 = (m01_0 + m10_0) * inv_1;
            (&q_13)->y_0 = f_5 * inv_1;
            (&q_13)->z_0 = (m12_0 + m21_0) * inv_1;
            (&q_13)->w_0 = (m20_0 - m02_0) * inv_1;
        }
    }
    else
    {
        float sum10_0 = m11_0 + m00_0;
        float opm22_0 = 1.0f + m22_0;
        if(sum10_0 <= 0.0f)
        {
            float f_6 = opm22_0 - sum10_0;
            float inv_2 = 0.5f / sqrt(f_6);
            (&q_13)->x_0 = (m02_0 + m20_0) * inv_2;
            (&q_13)->y_0 = (m12_0 + m21_0) * inv_2;
            (&q_13)->z_0 = f_6 * inv_2;
            (&q_13)->w_0 = (m01_0 - m10_0) * inv_2;
        }
        else
        {
            float f_7 = opm22_0 + sum10_0;
            float inv_3 = 0.5f / sqrt(f_7);
            (&q_13)->x_0 = (m12_0 - m21_0) * inv_3;
            (&q_13)->y_0 = (m20_0 - m02_0) * inv_3;
            (&q_13)->z_0 = (m01_0 - m10_0) * inv_3;
            (&q_13)->w_0 = f_7 * inv_3;
        }
    }
    return q_13;
}

void principal_axes_0(float3 r0_0, float3 r1_0, float3 r2_2, Quat_0 thread* rot_0, float3 thread* moments_0)
{
    array<float, int(3)> _S783 = { { r0_0.x, r0_0.y, r0_0.z } };
    array<float, int(3)> _S784 = { { r1_0.x, r1_0.y, r1_0.z } };
    array<float, int(3)> _S785 = { { r2_2.x, r2_2.y, r2_2.z } };
    thread array<array<float, int(3)>, int(3)> a_7;
    a_7[int(0)] = _S783;
    a_7[int(1)] = _S784;
    a_7[int(2)] = _S785;
    array<float, int(3)> _S786 = { { 1.0f, 0.0f, 0.0f } };
    array<float, int(3)> _S787 = { { 0.0f, 1.0f, 0.0f } };
    array<float, int(3)> _S788 = { { 0.0f, 0.0f, 1.0f } };
    thread array<array<float, int(3)>, int(3)> v_14;
    v_14[int(0)] = _S786;
    v_14[int(1)] = _S787;
    v_14[int(2)] = _S788;
    uint it_0 = 0U;
    for(;;)
    {
        if(it_0 < 32U)
        {
        }
        else
        {
            break;
        }
        uint q_14;
        if((abs(a_7[int(0)][int(2)])) > (abs(a_7[0U][1U])))
        {
            q_14 = 2U;
        }
        else
        {
            q_14 = 1U;
        }
        uint p_12;
        uint q_15;
        if((abs(a_7[int(1)][int(2)])) > (abs(a_7[0U][q_14])))
        {
            p_12 = 1U;
            q_15 = 2U;
        }
        else
        {
            p_12 = 0U;
            q_15 = q_14;
        }
        if((abs(a_7[p_12][q_15])) <= (9.99999982451670044e-15f * max(max(abs(a_7[int(0)][int(0)]), abs(a_7[int(1)][int(1)])), max(abs(a_7[int(2)][int(2)]), 1.00000000317107685e-30f))))
        {
            break;
        }
        float theta_0 = 0.5f * atan2(2.0f * a_7[p_12][q_15], a_7[q_15][q_15] - a_7[p_12][p_12]);
        float s_9 = sin(theta_0);
        float c_14 = cos(theta_0);
        float app_0 = a_7[p_12][p_12];
        float aqq_0 = a_7[q_15][q_15];
        float apq_0 = a_7[p_12][q_15];
        uint k_24 = 0U;
        for(;;)
        {
            if(k_24 < 3U)
            {
            }
            else
            {
                break;
            }
            bool _S789;
            if(k_24 != p_12)
            {
                _S789 = k_24 != q_15;
            }
            else
            {
                _S789 = false;
            }
            if(_S789)
            {
                float kp_0 = a_7[k_24][p_12];
                float kq_0 = a_7[k_24][q_15];
                float _S790 = c_14 * a_7[k_24][p_12] - s_9 * a_7[k_24][q_15];
                a_7[k_24][p_12] = _S790;
                a_7[p_12][k_24] = _S790;
                float _S791 = s_9 * kp_0 + c_14 * kq_0;
                a_7[k_24][q_15] = _S791;
                a_7[q_15][k_24] = _S791;
            }
            k_24 = k_24 + 1U;
        }
        float _S792 = c_14 * c_14;
        float _S793 = 2.0f * s_9 * c_14 * apq_0;
        float _S794 = s_9 * s_9;
        a_7[p_12][p_12] = _S792 * app_0 - _S793 + _S794 * aqq_0;
        a_7[q_15][q_15] = _S794 * app_0 + _S793 + _S792 * aqq_0;
        a_7[p_12][q_15] = 0.0f;
        a_7[q_15][p_12] = 0.0f;
        uint row_0 = 0U;
        for(;;)
        {
            if(row_0 < 3U)
            {
            }
            else
            {
                break;
            }
            float kp_1 = v_14[row_0][p_12];
            float kq_1 = v_14[row_0][q_15];
            v_14[row_0][p_12] = c_14 * v_14[row_0][p_12] - s_9 * v_14[row_0][q_15];
            v_14[row_0][q_15] = s_9 * kp_1 + c_14 * kq_1;
            row_0 = row_0 + 1U;
        }
        it_0 = it_0 + 1U;
    }
    float3 x_5 = float3(v_14[int(0)][int(0)], v_14[int(1)][int(0)], v_14[int(2)][int(0)]);
    float3 y_1 = float3(v_14[int(0)][int(1)], v_14[int(1)][int(1)], v_14[int(2)][int(1)]);
    float3 z_1 = float3(v_14[int(0)][int(2)], v_14[int(1)][int(2)], v_14[int(2)][int(2)]);
    float3 z_2;
    if((dot(cross(x_5, y_1), z_1)) < 0.0f)
    {
        z_2 = - z_1;
    }
    else
    {
        z_2 = z_1;
    }
    thread Quat_0 _S795 = quat_from_columns_0(x_5, y_1, z_2);
    Quat_0 _S796 = normalized_0(&_S795);
    *rot_0 = _S796;
    *moments_0 = float3(a_7[int(0)][int(0)], a_7[int(1)][int(1)], a_7[int(2)][int(2)]);
    return;
}

Quat_0 rot_to_rubble_0(const Quat_0 thread* q_16)
{
    thread Quat_0 axes_1;
    (&axes_1)->w_0 = 0.70710676908493042f;
    (&axes_1)->x_0 = -0.70710676908493042f;
    (&axes_1)->y_0 = 0.0f;
    (&axes_1)->z_0 = 0.0f;
    thread Quat_0 _S797 = axes_1;
    Quat_0 _S798 = quat_mul_0(&_S797, q_16);
    thread Quat_0 _S799 = _S798;
    Quat_0 _S800 = normalized_0(&_S799);
    return _S800;
}

uint stage_0(uint c_15, KernelContext_0 thread* kernelContext_125)
{
    return 2U * kernelContext_125->params_0->body_count_0 + 9U * c_15;
}

float4 quat_vec_0(const Quat_0 thread* q_17)
{
    return float4(q_17->x_0, q_17->y_0, q_17->z_0, q_17->w_0);
}

uint frame_step_0(KernelContext_0 thread* kernelContext_126)
{
    uint _S801 = w_frame_0(kernelContext_126);
    return *(kernelContext_126->work_0+(_S801 + 1U));
}

[[kernel]] void fr_piece(uint3 id_19 [[thread_position_in_grid]], FractureParams_0 constant* params_22 [[buffer(0)]], atomic<uint> device* atom_22 [[buffer(5)]], uint device* work_22 [[buffer(4)]], uint device* sort_22 [[buffer(11)]], packed_float4 device* loads_22 [[buffer(12)]], packed_float4 device* frames_22 [[buffer(6)]], packed_float4 device* bodies_22 [[buffer(7)]], packed_float4 device* chunks_22 [[buffer(1)]], Record_natural_0 device* manifolds_22 [[buffer(10)]], packed_uint4 device* bonds_22 [[buffer(2)]], uint device* args_22 [[buffer(13)]], uint device* info_22 [[buffer(15)]], ScanParams_0 constant* scan_22 [[buffer(14)]], packed_float4 device* parts_22 [[buffer(3)]], packed_float4 device* colliders_22 [[buffer(8)]], packed_uint4 device* collider_info_22 [[buffer(9)]], packed_float4 device* view_chunks_22 [[buffer(17)]], ViewParams_0 constant* view_22 [[buffer(16)]], packed_float4 device* objects_22 [[buffer(18)]], uint device* shot_bodies_22 [[buffer(20)]], float device* lines_22 [[buffer(19)]], packed_float4 device* geometry_22 [[buffer(21)]], packed_float4 device* shots_22 [[buffer(22)]], packed_float4 device* lp_22 [[buffer(24)]], packed_float4 device* ext_23 [[buffer(23)]], packed_float4 device* engine_contacts_22 [[buffer(25)]], CrushParams_0 constant* crush_22 [[buffer(28)]], packed_float4 device* crush_rw_22 [[buffer(27)]], packed_float4 device* crush_tab_22 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_127;
    (&kernelContext_127)->params_0 = params_22;
    (&kernelContext_127)->atom_0 = atom_22;
    (&kernelContext_127)->work_0 = work_22;
    (&kernelContext_127)->sort_0 = sort_22;
    (&kernelContext_127)->loads_0 = loads_22;
    (&kernelContext_127)->frames_0 = frames_22;
    (&kernelContext_127)->bodies_0 = bodies_22;
    (&kernelContext_127)->chunks_0 = chunks_22;
    (&kernelContext_127)->manifolds_0 = manifolds_22;
    (&kernelContext_127)->bonds_0 = bonds_22;
    (&kernelContext_127)->args_0 = args_22;
    (&kernelContext_127)->info_0 = info_22;
    (&kernelContext_127)->scan_0 = scan_22;
    (&kernelContext_127)->parts_0 = parts_22;
    (&kernelContext_127)->colliders_0 = colliders_22;
    (&kernelContext_127)->collider_info_0 = collider_info_22;
    (&kernelContext_127)->view_chunks_0 = view_chunks_22;
    (&kernelContext_127)->view_0 = view_22;
    (&kernelContext_127)->objects_0 = objects_22;
    (&kernelContext_127)->shot_bodies_0 = shot_bodies_22;
    (&kernelContext_127)->lines_0 = lines_22;
    (&kernelContext_127)->geometry_0 = geometry_22;
    (&kernelContext_127)->shots_0 = shots_22;
    (&kernelContext_127)->lp_0 = lp_22;
    (&kernelContext_127)->ext_0 = ext_23;
    (&kernelContext_127)->engine_contacts_0 = engine_contacts_22;
    (&kernelContext_127)->crush_0 = crush_22;
    (&kernelContext_127)->crush_rw_0 = crush_rw_22;
    (&kernelContext_127)->crush_tab_0 = crush_tab_22;
    threadgroup array<uint, int(1024)> g_scan_22;
    (&kernelContext_127)->g_scan_0 = &g_scan_22;
    threadgroup array<float, int(64)> g_il_best_22;
    (&kernelContext_127)->g_il_best_0 = &g_il_best_22;
    threadgroup array<float, int(256)> g_gi_x_22;
    (&kernelContext_127)->g_gi_x_0 = &g_gi_x_22;
    threadgroup array<float, int(256)> g_gi_m_22;
    (&kernelContext_127)->g_gi_m_0 = &g_gi_m_22;
    threadgroup array<uint, int(1280)> g_gi_lo_22;
    (&kernelContext_127)->g_gi_lo_0 = &g_gi_lo_22;
    threadgroup array<uint, int(1280)> g_gi_hi_22;
    (&kernelContext_127)->g_gi_hi_0 = &g_gi_hi_22;
    uint c_16 = id_19.x;
    bool _S802 = is_root_0(c_16, &kernelContext_127);
    if(!_S802)
    {
        return;
    }
    uint _S803 = body_of_0(c_16, &kernelContext_127);
    uint pb_0 = 7U * _S803;
    uint _S804 = a_sums_0(&kernelContext_127);
    uint at_11 = _S804 + 20U * c_16;
    float _S805 = read64_0(at_11, (&kernelContext_127)->params_0->scale_m_0, &kernelContext_127);
    float _S806 = read64_0(at_11 + 2U, (&kernelContext_127)->params_0->scale_s_0, &kernelContext_127);
    float _S807 = read64_0(at_11 + 4U, (&kernelContext_127)->params_0->scale_s_0, &kernelContext_127);
    float _S808 = read64_0(at_11 + 6U, (&kernelContext_127)->params_0->scale_s_0, &kernelContext_127);
    float3 d_20 = float3(_S806, _S807, _S808) / float3(max(_S805, 1.00000000317107685e-30f)) ;
    float _S809 = read64_0(at_11 + 8U, (&kernelContext_127)->params_0->scale_j_0, &kernelContext_127);
    float _S810 = read64_0(at_11 + 10U, (&kernelContext_127)->params_0->scale_j_0, &kernelContext_127);
    float _S811 = read64_0(at_11 + 12U, (&kernelContext_127)->params_0->scale_j_0, &kernelContext_127);
    float _S812 = read64_0(at_11 + 14U, (&kernelContext_127)->params_0->scale_j_0, &kernelContext_127);
    float _S813 = read64_0(at_11 + 16U, (&kernelContext_127)->params_0->scale_j_0, &kernelContext_127);
    float _S814 = read64_0(at_11 + 18U, (&kernelContext_127)->params_0->scale_j_0, &kernelContext_127);
    float dd_1 = dot(d_20, d_20);
    float _S815 = d_20.x;
    float _S816 = _S805 * _S815;
    float _S817 = d_20.y;
    float _S818 = _S812 + _S816 * _S817;
    float _S819 = d_20.z;
    float _S820 = _S813 + _S816 * _S819;
    float _S821 = _S814 + _S805 * _S817 * _S819;
    float3 com_1 = (float4(*((&kernelContext_127)->chunks_0+4U * c_16)) ).xyz + d_20;
    thread Quat_0 principal_0;
    thread float3 moments_1;
    principal_axes_0(float3(_S809 - _S805 * (dd_1 - _S815 * _S815), _S818, _S820), float3(_S818, _S810 - _S805 * (dd_1 - _S817 * _S817), _S821), float3(_S820, _S821, _S811 - _S805 * (dd_1 - _S819 * _S819)), &principal_0, &moments_1);
    uint _S822 = a_anchor_0(&kernelContext_127);
    uint _S823 = atomic_load_explicit((&kernelContext_127)->atom_0+(_S822 + c_16), memory_order_relaxed);
    bool anchored_0 = _S823 != 0U;
    thread Quat_0 q_18;
    thread float3 origin_4;
    structure_pose_0(_S803, pb_0, &q_18, &origin_4, &kernelContext_127);
    float3 p_parent_0 = (float4(*((&kernelContext_127)->bodies_0+pb_0)) ).xyz;
    float3 v_parent_0 = (float4(*((&kernelContext_127)->bodies_0+(pb_0 + 3U))) ).xyz;
    float3 w_parent_0 = (float4(*((&kernelContext_127)->bodies_0+(pb_0 + 4U))) ).xyz;
    thread Quat_0 _S824 = q_18;
    float3 _S825 = rotate_0(&_S824, com_1);
    float3 pos_0 = to_rubble_0(origin_4 + _S825);
    thread Quat_0 _S826 = q_18;
    thread Quat_0 _S827 = principal_0;
    Quat_0 _S828 = quat_mul_0(&_S826, &_S827);
    thread Quat_0 _S829 = _S828;
    Quat_0 _S830 = normalized_0(&_S829);
    thread Quat_0 _S831 = _S830;
    Quat_0 _S832 = rot_to_rubble_0(&_S831);
    bool _S833;
    if(anchored_0)
    {
        _S833 = true;
    }
    else
    {
        _S833 = !(_S805 > 0.0f);
    }
    float inv_mass_3;
    if(_S833)
    {
        inv_mass_3 = 0.0f;
    }
    else
    {
        inv_mass_3 = 1.0f / _S805;
    }
    float3 _S834 = float3(0.0f) ;
    float3 inv_inertia_0;
    if(!anchored_0)
    {
        float _S835;
        if((moments_1.x) > 0.0f)
        {
            _S835 = 1.0f / moments_1.x;
        }
        else
        {
            _S835 = 0.0f;
        }
        float _S836;
        if((moments_1.y) > 0.0f)
        {
            _S836 = 1.0f / moments_1.y;
        }
        else
        {
            _S836 = 0.0f;
        }
        float _S837;
        if((moments_1.z) > 0.0f)
        {
            _S837 = 1.0f / moments_1.z;
        }
        else
        {
            _S837 = 0.0f;
        }
        inv_inertia_0 = float3(_S835, _S836, _S837);
    }
    else
    {
        inv_inertia_0 = _S834;
    }
    float3 velocity_0;
    if(anchored_0)
    {
        velocity_0 = _S834;
    }
    else
    {
        velocity_0 = v_parent_0 + cross(w_parent_0, pos_0 - p_parent_0);
    }
    float3 spin_0;
    if(anchored_0)
    {
        spin_0 = _S834;
    }
    else
    {
        spin_0 = w_parent_0;
    }
    uint flags_0;
    if(anchored_0)
    {
        flags_0 = 0U;
    }
    else
    {
        flags_0 = 9U;
    }
    uint _S838 = stage_0(c_16, &kernelContext_127);
    *((&kernelContext_127)->frames_0+_S838) = packed_float4(float4(pos_0, inv_mass_3)) ;
    packed_float4 device* _S839 = (&kernelContext_127)->frames_0+(_S838 + 1U);
    thread Quat_0 _S840 = _S832;
    float4 _S841 = quat_vec_0(&_S840);
    *_S839 = packed_float4(_S841) ;
    *((&kernelContext_127)->frames_0+(_S838 + 2U)) = packed_float4(float4(inv_inertia_0, (as_type<float>((flags_0))))) ;
    *((&kernelContext_127)->frames_0+(_S838 + 3U)) = packed_float4(float4(velocity_0, 0.0f)) ;
    packed_float4 device* _S842 = (&kernelContext_127)->frames_0+(_S838 + 4U);
    uint _S843 = frame_step_0(&kernelContext_127);
    *_S842 = packed_float4(float4(spin_0, (as_type<float>((_S843))))) ;
    *((&kernelContext_127)->frames_0+(_S838 + 5U)) = packed_float4(float4(0.0f) ) ;
    *((&kernelContext_127)->frames_0+(_S838 + 6U)) = packed_float4(float4(0.0f, 0.0f, 0.0f, 1.0f)) ;
    *((&kernelContext_127)->frames_0+(_S838 + 7U)) = packed_float4(float4(com_1, (float4(*((&kernelContext_127)->frames_0+2U * _S803)) ).w)) ;
    packed_float4 device* _S844 = (&kernelContext_127)->frames_0+(_S838 + 8U);
    thread Quat_0 _S845 = principal_0;
    float4 _S846 = quat_vec_0(&_S845);
    *_S844 = packed_float4(_S846) ;
    return;
}

uint f_events_0(KernelContext_0 thread* kernelContext_128)
{
    return 2U * kernelContext_128->params_0->body_count_0 + 9U * kernelContext_128->params_0->chunk_count_0 + 3U * kernelContext_128->params_0->body_count_0;
}

[[kernel]] void fr_commit(uint3 id_20 [[thread_position_in_grid]], FractureParams_0 constant* params_23 [[buffer(0)]], atomic<uint> device* atom_23 [[buffer(5)]], uint device* work_23 [[buffer(4)]], uint device* sort_23 [[buffer(11)]], packed_float4 device* loads_23 [[buffer(12)]], packed_float4 device* frames_23 [[buffer(6)]], packed_float4 device* bodies_23 [[buffer(7)]], packed_float4 device* chunks_23 [[buffer(1)]], Record_natural_0 device* manifolds_23 [[buffer(10)]], packed_uint4 device* bonds_23 [[buffer(2)]], uint device* args_23 [[buffer(13)]], uint device* info_23 [[buffer(15)]], ScanParams_0 constant* scan_23 [[buffer(14)]], packed_float4 device* parts_23 [[buffer(3)]], packed_float4 device* colliders_23 [[buffer(8)]], packed_uint4 device* collider_info_23 [[buffer(9)]], packed_float4 device* view_chunks_23 [[buffer(17)]], ViewParams_0 constant* view_23 [[buffer(16)]], packed_float4 device* objects_23 [[buffer(18)]], uint device* shot_bodies_23 [[buffer(20)]], float device* lines_23 [[buffer(19)]], packed_float4 device* geometry_23 [[buffer(21)]], packed_float4 device* shots_23 [[buffer(22)]], packed_float4 device* lp_23 [[buffer(24)]], packed_float4 device* ext_24 [[buffer(23)]], packed_float4 device* engine_contacts_23 [[buffer(25)]], CrushParams_0 constant* crush_23 [[buffer(28)]], packed_float4 device* crush_rw_23 [[buffer(27)]], packed_float4 device* crush_tab_23 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_129;
    (&kernelContext_129)->params_0 = params_23;
    (&kernelContext_129)->atom_0 = atom_23;
    (&kernelContext_129)->work_0 = work_23;
    (&kernelContext_129)->sort_0 = sort_23;
    (&kernelContext_129)->loads_0 = loads_23;
    (&kernelContext_129)->frames_0 = frames_23;
    (&kernelContext_129)->bodies_0 = bodies_23;
    (&kernelContext_129)->chunks_0 = chunks_23;
    (&kernelContext_129)->manifolds_0 = manifolds_23;
    (&kernelContext_129)->bonds_0 = bonds_23;
    (&kernelContext_129)->args_0 = args_23;
    (&kernelContext_129)->info_0 = info_23;
    (&kernelContext_129)->scan_0 = scan_23;
    (&kernelContext_129)->parts_0 = parts_23;
    (&kernelContext_129)->colliders_0 = colliders_23;
    (&kernelContext_129)->collider_info_0 = collider_info_23;
    (&kernelContext_129)->view_chunks_0 = view_chunks_23;
    (&kernelContext_129)->view_0 = view_23;
    (&kernelContext_129)->objects_0 = objects_23;
    (&kernelContext_129)->shot_bodies_0 = shot_bodies_23;
    (&kernelContext_129)->lines_0 = lines_23;
    (&kernelContext_129)->geometry_0 = geometry_23;
    (&kernelContext_129)->shots_0 = shots_23;
    (&kernelContext_129)->lp_0 = lp_23;
    (&kernelContext_129)->ext_0 = ext_24;
    (&kernelContext_129)->engine_contacts_0 = engine_contacts_23;
    (&kernelContext_129)->crush_0 = crush_23;
    (&kernelContext_129)->crush_rw_0 = crush_rw_23;
    (&kernelContext_129)->crush_tab_0 = crush_tab_23;
    threadgroup array<uint, int(1024)> g_scan_23;
    (&kernelContext_129)->g_scan_0 = &g_scan_23;
    threadgroup array<float, int(64)> g_il_best_23;
    (&kernelContext_129)->g_il_best_0 = &g_il_best_23;
    threadgroup array<float, int(256)> g_gi_x_23;
    (&kernelContext_129)->g_gi_x_0 = &g_gi_x_23;
    threadgroup array<float, int(256)> g_gi_m_23;
    (&kernelContext_129)->g_gi_m_0 = &g_gi_m_23;
    threadgroup array<uint, int(1280)> g_gi_lo_23;
    (&kernelContext_129)->g_gi_lo_0 = &g_gi_lo_23;
    threadgroup array<uint, int(1280)> g_gi_hi_23;
    (&kernelContext_129)->g_gi_hi_0 = &g_gi_hi_23;
    uint c_17 = id_20.x;
    bool _S847 = is_root_0(c_17, &kernelContext_129);
    if(!_S847)
    {
        return;
    }
    uint _S848 = w_slot_0(&kernelContext_129);
    uint slot_3 = *((&kernelContext_129)->work_0+(_S848 + c_17));
    uint _S849 = stage_0(c_17, &kernelContext_129);
    uint region_5 = 0U;
    for(;;)
    {
        if(region_5 < 2U)
        {
        }
        else
        {
            break;
        }
        uint w_4 = 0U;
        for(;;)
        {
            if(w_4 < 7U)
            {
            }
            else
            {
                break;
            }
            *((&kernelContext_129)->bodies_0+(7U * (slot_3 + region_5 * (&kernelContext_129)->params_0->max_bodies_0) + w_4)) = packed_float4(float4(*((&kernelContext_129)->frames_0+(_S849 + w_4))) ) ;
            w_4 = w_4 + 1U;
        }
        region_5 = region_5 + 1U;
    }
    uint _S850 = 2U * slot_3;
    uint _S851 = _S849 + 7U;
    *((&kernelContext_129)->frames_0+_S850) = packed_float4(float4(*((&kernelContext_129)->frames_0+_S851)) ) ;
    uint _S852 = _S849 + 8U;
    *((&kernelContext_129)->frames_0+(_S850 + 1U)) = packed_float4(float4(*((&kernelContext_129)->frames_0+_S852)) ) ;
    if(((&kernelContext_129)->params_0->ev_frames_cap_0) != 0U)
    {
        uint _S853 = a_counters_1(&kernelContext_129);
        uint i_12 = atomic_fetch_add_explicit((&kernelContext_129)->atom_0+(_S853 + 22U), 1U, memory_order_relaxed);
        if(i_12 < ((&kernelContext_129)->params_0->ev_frames_cap_0))
        {
            uint _S854 = f_events_0(&kernelContext_129);
            uint at_12 = _S854 + 3U * i_12;
            *((&kernelContext_129)->frames_0+at_12) = packed_float4(float4((as_type<float>((slot_3))), 0.0f, 0.0f, 0.0f)) ;
            *((&kernelContext_129)->frames_0+(at_12 + 1U)) = packed_float4(float4(*((&kernelContext_129)->frames_0+_S851)) ) ;
            *((&kernelContext_129)->frames_0+(at_12 + 2U)) = packed_float4(float4(*((&kernelContext_129)->frames_0+_S852)) ) ;
        }
        else
        {
            uint _S855 = atomic_fetch_or_explicit((&kernelContext_129)->atom_0+(_S853 + 3U), 128U, memory_order_relaxed);
        }
    }
    return;
}

[[kernel]] void fr_reparent(uint3 id_21 [[thread_position_in_grid]], FractureParams_0 constant* params_24 [[buffer(0)]], atomic<uint> device* atom_24 [[buffer(5)]], uint device* work_24 [[buffer(4)]], uint device* sort_24 [[buffer(11)]], packed_float4 device* loads_24 [[buffer(12)]], packed_float4 device* frames_24 [[buffer(6)]], packed_float4 device* bodies_24 [[buffer(7)]], packed_float4 device* chunks_24 [[buffer(1)]], Record_natural_0 device* manifolds_24 [[buffer(10)]], packed_uint4 device* bonds_24 [[buffer(2)]], uint device* args_24 [[buffer(13)]], uint device* info_24 [[buffer(15)]], ScanParams_0 constant* scan_24 [[buffer(14)]], packed_float4 device* parts_24 [[buffer(3)]], packed_float4 device* colliders_24 [[buffer(8)]], packed_uint4 device* collider_info_24 [[buffer(9)]], packed_float4 device* view_chunks_24 [[buffer(17)]], ViewParams_0 constant* view_24 [[buffer(16)]], packed_float4 device* objects_24 [[buffer(18)]], uint device* shot_bodies_24 [[buffer(20)]], float device* lines_24 [[buffer(19)]], packed_float4 device* geometry_24 [[buffer(21)]], packed_float4 device* shots_24 [[buffer(22)]], packed_float4 device* lp_24 [[buffer(24)]], packed_float4 device* ext_25 [[buffer(23)]], packed_float4 device* engine_contacts_24 [[buffer(25)]], CrushParams_0 constant* crush_24 [[buffer(28)]], packed_float4 device* crush_rw_24 [[buffer(27)]], packed_float4 device* crush_tab_24 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_130;
    (&kernelContext_130)->params_0 = params_24;
    (&kernelContext_130)->atom_0 = atom_24;
    (&kernelContext_130)->work_0 = work_24;
    (&kernelContext_130)->sort_0 = sort_24;
    (&kernelContext_130)->loads_0 = loads_24;
    (&kernelContext_130)->frames_0 = frames_24;
    (&kernelContext_130)->bodies_0 = bodies_24;
    (&kernelContext_130)->chunks_0 = chunks_24;
    (&kernelContext_130)->manifolds_0 = manifolds_24;
    (&kernelContext_130)->bonds_0 = bonds_24;
    (&kernelContext_130)->args_0 = args_24;
    (&kernelContext_130)->info_0 = info_24;
    (&kernelContext_130)->scan_0 = scan_24;
    (&kernelContext_130)->parts_0 = parts_24;
    (&kernelContext_130)->colliders_0 = colliders_24;
    (&kernelContext_130)->collider_info_0 = collider_info_24;
    (&kernelContext_130)->view_chunks_0 = view_chunks_24;
    (&kernelContext_130)->view_0 = view_24;
    (&kernelContext_130)->objects_0 = objects_24;
    (&kernelContext_130)->shot_bodies_0 = shot_bodies_24;
    (&kernelContext_130)->lines_0 = lines_24;
    (&kernelContext_130)->geometry_0 = geometry_24;
    (&kernelContext_130)->shots_0 = shots_24;
    (&kernelContext_130)->lp_0 = lp_24;
    (&kernelContext_130)->ext_0 = ext_25;
    (&kernelContext_130)->engine_contacts_0 = engine_contacts_24;
    (&kernelContext_130)->crush_0 = crush_24;
    (&kernelContext_130)->crush_rw_0 = crush_rw_24;
    (&kernelContext_130)->crush_tab_0 = crush_tab_24;
    threadgroup array<uint, int(1024)> g_scan_24;
    (&kernelContext_130)->g_scan_0 = &g_scan_24;
    threadgroup array<float, int(64)> g_il_best_24;
    (&kernelContext_130)->g_il_best_0 = &g_il_best_24;
    threadgroup array<float, int(256)> g_gi_x_24;
    (&kernelContext_130)->g_gi_x_0 = &g_gi_x_24;
    threadgroup array<float, int(256)> g_gi_m_24;
    (&kernelContext_130)->g_gi_m_0 = &g_gi_m_24;
    threadgroup array<uint, int(1280)> g_gi_lo_24;
    (&kernelContext_130)->g_gi_lo_0 = &g_gi_lo_24;
    threadgroup array<uint, int(1280)> g_gi_hi_24;
    (&kernelContext_130)->g_gi_hi_0 = &g_gi_hi_24;
    uint c_18 = id_21.x;
    bool _S856 = live_0(c_18, &kernelContext_130);
    bool _S857;
    if(!_S856)
    {
        _S857 = true;
    }
    else
    {
        uint _S858 = body_of_0(c_18, &kernelContext_130);
        bool _S859 = dirty_0(_S858, &kernelContext_130);
        _S857 = !_S859;
    }
    if(_S857)
    {
        return;
    }
    uint _S860 = w_label_0(&kernelContext_130);
    uint device* _S861 = (&kernelContext_130)->work_0+(_S860 + c_18);
    uint r_23 = *_S861;
    uint _S862 = w_slot_0(&kernelContext_130);
    uint device* _S863 = (&kernelContext_130)->work_0+(_S862 + *_S861);
    uint slot_4 = *_S863;
    uint _S864 = body_of_0(c_18, &kernelContext_130);
    if((*_S863) != _S864)
    {
        _S857 = ((&kernelContext_130)->params_0->ev_moved_cap_0) != 0U;
    }
    else
    {
        _S857 = false;
    }
    if(_S857)
    {
        uint _S865 = a_counters_1(&kernelContext_130);
        uint i_13 = atomic_fetch_add_explicit((&kernelContext_130)->atom_0+(_S865 + 21U), 1U, memory_order_relaxed);
        if(i_13 < ((&kernelContext_130)->params_0->ev_moved_cap_0))
        {
            uint _S866 = a_moved_0(&kernelContext_130);
            uint _S867 = _S866 + 2U * i_13;
            atomic_store_explicit((&kernelContext_130)->atom_0+_S867, c_18, memory_order_relaxed);
            atomic_store_explicit((&kernelContext_130)->atom_0+(_S867 + 1U), slot_4, memory_order_relaxed);
        }
        else
        {
            uint _S868 = atomic_fetch_or_explicit((&kernelContext_130)->atom_0+(_S865 + 3U), 128U, memory_order_relaxed);
        }
    }
    *((&kernelContext_130)->work_0+(w_body_0() + c_18)) = slot_4;
    uint _S869 = 2U * slot_4;
    float3 _S870 = (float4(*((&kernelContext_130)->frames_0+_S869)) ).xyz;
    thread Quat_0 _S871 = quat_of_0(float4(*((&kernelContext_130)->frames_0+(_S869 + 1U))) );
    Quat_0 _S872 = conj_0(&_S871);
    float inv_mass_4 = (float4(*((&kernelContext_130)->bodies_0+7U * slot_4)) ).w;
    float _S873;
    if(inv_mass_4 > 0.0f)
    {
        _S873 = 1.0f / inv_mass_4;
    }
    else
    {
        _S873 = float_bits_0(2139095040U);
    }
    float4 _S874 = float4(*((&kernelContext_130)->chunks_0+(4U * c_18 + 2U))) ;
    uint first_1 = (as_type<uint>((_S874.z)));
    uint _S875 = (as_type<uint>((_S874.w)));
    float4 _S876 = float4(*((&kernelContext_130)->chunks_0+(4U * r_23 + 3U))) ;
    uint p_13 = first_1;
    for(;;)
    {
        if(p_13 < (first_1 + _S875))
        {
        }
        else
        {
            break;
        }
        uint _S877 = 2U * p_13;
        float4 _S878 = float4(*((&kernelContext_130)->parts_0+_S877)) ;
        uint col_0 = (as_type<uint>((_S878.w)));
        Quat_0 rot_1 = quat_of_0(float4(*((&kernelContext_130)->parts_0+(_S877 + 1U))) );
        uint _S879 = 4U * col_0;
        float4 _S880 = float4(*((&kernelContext_130)->colliders_0+_S879)) ;
        *((&kernelContext_130)->colliders_0+_S879) = packed_float4(float4((as_type<float>((slot_4))), _S880.y, _S880.z, _S880.w)) ;
        uint _S881 = _S879 + 1U;
        packed_float4 device* _S882 = (&kernelContext_130)->colliders_0+_S881;
        float3 _S883 = _S878.xyz - _S870;
        thread Quat_0 _S884 = _S872;
        float3 _S885 = rotate_0(&_S884, _S883);
        *_S882 = packed_float4(float4(_S885, (float4(*((&kernelContext_130)->colliders_0+_S881)) ).w)) ;
        packed_float4 device* _S886 = (&kernelContext_130)->colliders_0+(_S879 + 2U);
        thread Quat_0 _S887 = _S872;
        thread Quat_0 _S888 = rot_1;
        Quat_0 _S889 = quat_mul_0(&_S887, &_S888);
        thread Quat_0 _S890 = _S889;
        Quat_0 _S891 = normalized_0(&_S890);
        thread Quat_0 _S892 = _S891;
        float4 _S893 = quat_vec_0(&_S892);
        *_S886 = packed_float4(_S893) ;
        uint _S894 = 2U * col_0;
        uint4 _S895 = uint4(*((&kernelContext_130)->collider_info_0+_S894)) ;
        *((&kernelContext_130)->collider_info_0+_S894) = packed_uint4(uint4(_S895.x, slot_4, _S895.z, _S895.w)) ;
        *((&kernelContext_130)->collider_info_0+(_S894 + 1U)) = packed_uint4(uint4((as_type<uint>((_S873))), (as_type<uint>((_S876.x))), (as_type<uint>((_S876.w))), 0U)) ;
        p_13 = p_13 + 1U;
    }
    return;
}

[[kernel]] void fr_body_clear(uint3 id_22 [[thread_position_in_grid]], FractureParams_0 constant* params_25 [[buffer(0)]], atomic<uint> device* atom_25 [[buffer(5)]], uint device* work_25 [[buffer(4)]], uint device* sort_25 [[buffer(11)]], packed_float4 device* loads_25 [[buffer(12)]], packed_float4 device* frames_25 [[buffer(6)]], packed_float4 device* bodies_25 [[buffer(7)]], packed_float4 device* chunks_25 [[buffer(1)]], Record_natural_0 device* manifolds_25 [[buffer(10)]], packed_uint4 device* bonds_25 [[buffer(2)]], uint device* args_25 [[buffer(13)]], uint device* info_25 [[buffer(15)]], ScanParams_0 constant* scan_25 [[buffer(14)]], packed_float4 device* parts_25 [[buffer(3)]], packed_float4 device* colliders_25 [[buffer(8)]], packed_uint4 device* collider_info_25 [[buffer(9)]], packed_float4 device* view_chunks_25 [[buffer(17)]], ViewParams_0 constant* view_25 [[buffer(16)]], packed_float4 device* objects_25 [[buffer(18)]], uint device* shot_bodies_25 [[buffer(20)]], float device* lines_25 [[buffer(19)]], packed_float4 device* geometry_25 [[buffer(21)]], packed_float4 device* shots_25 [[buffer(22)]], packed_float4 device* lp_25 [[buffer(24)]], packed_float4 device* ext_26 [[buffer(23)]], packed_float4 device* engine_contacts_25 [[buffer(25)]], CrushParams_0 constant* crush_25 [[buffer(28)]], packed_float4 device* crush_rw_25 [[buffer(27)]], packed_float4 device* crush_tab_25 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_131;
    (&kernelContext_131)->params_0 = params_25;
    (&kernelContext_131)->atom_0 = atom_25;
    (&kernelContext_131)->work_0 = work_25;
    (&kernelContext_131)->sort_0 = sort_25;
    (&kernelContext_131)->loads_0 = loads_25;
    (&kernelContext_131)->frames_0 = frames_25;
    (&kernelContext_131)->bodies_0 = bodies_25;
    (&kernelContext_131)->chunks_0 = chunks_25;
    (&kernelContext_131)->manifolds_0 = manifolds_25;
    (&kernelContext_131)->bonds_0 = bonds_25;
    (&kernelContext_131)->args_0 = args_25;
    (&kernelContext_131)->info_0 = info_25;
    (&kernelContext_131)->scan_0 = scan_25;
    (&kernelContext_131)->parts_0 = parts_25;
    (&kernelContext_131)->colliders_0 = colliders_25;
    (&kernelContext_131)->collider_info_0 = collider_info_25;
    (&kernelContext_131)->view_chunks_0 = view_chunks_25;
    (&kernelContext_131)->view_0 = view_25;
    (&kernelContext_131)->objects_0 = objects_25;
    (&kernelContext_131)->shot_bodies_0 = shot_bodies_25;
    (&kernelContext_131)->lines_0 = lines_25;
    (&kernelContext_131)->geometry_0 = geometry_25;
    (&kernelContext_131)->shots_0 = shots_25;
    (&kernelContext_131)->lp_0 = lp_25;
    (&kernelContext_131)->ext_0 = ext_26;
    (&kernelContext_131)->engine_contacts_0 = engine_contacts_25;
    (&kernelContext_131)->crush_0 = crush_25;
    (&kernelContext_131)->crush_rw_0 = crush_rw_25;
    (&kernelContext_131)->crush_tab_0 = crush_tab_25;
    threadgroup array<uint, int(1024)> g_scan_25;
    (&kernelContext_131)->g_scan_0 = &g_scan_25;
    threadgroup array<float, int(64)> g_il_best_25;
    (&kernelContext_131)->g_il_best_0 = &g_il_best_25;
    threadgroup array<float, int(256)> g_gi_x_25;
    (&kernelContext_131)->g_gi_x_0 = &g_gi_x_25;
    threadgroup array<float, int(256)> g_gi_m_25;
    (&kernelContext_131)->g_gi_m_0 = &g_gi_m_25;
    threadgroup array<uint, int(1280)> g_gi_lo_25;
    (&kernelContext_131)->g_gi_lo_0 = &g_gi_lo_25;
    threadgroup array<uint, int(1280)> g_gi_hi_25;
    (&kernelContext_131)->g_gi_hi_0 = &g_gi_hi_25;
    uint s_10 = id_22.x;
    if(s_10 >= (params_25->body_count_0))
    {
        return;
    }
    uint _S896 = a_dirty_0(&kernelContext_131);
    atomic_store_explicit((&kernelContext_131)->atom_0+(_S896 + s_10), 0U, memory_order_relaxed);
    return;
}

float3 slot_color_0(uint slot_5)
{
    float h_5 = fract(float(slot_5) * 0.6180340051651001f) * 6.0f;
    float f_8 = fract(h_5);
    float q_19 = 0.92000001668930054f * (1.0f - 0.62000000476837158f * f_8);
    float t_10 = 0.92000001668930054f * (1.0f - 0.62000000476837158f * (1.0f - f_8));
    uint k_25 = uint(h_5);
    float3 _S897;
    if(k_25 == 0U)
    {
        _S897 = float3(0.92000001668930054f, t_10, 0.34959998726844788f);
    }
    else
    {
        if(k_25 == 1U)
        {
            _S897 = float3(q_19, 0.92000001668930054f, 0.34959998726844788f);
        }
        else
        {
            if(k_25 == 2U)
            {
                _S897 = float3(0.34959998726844788f, 0.92000001668930054f, t_10);
            }
            else
            {
                if(k_25 == 3U)
                {
                    _S897 = float3(0.34959998726844788f, q_19, 0.92000001668930054f);
                }
                else
                {
                    if(k_25 == 4U)
                    {
                        _S897 = float3(t_10, 0.34959998726844788f, 0.92000001668930054f);
                    }
                    else
                    {
                        _S897 = float3(0.92000001668930054f, 0.34959998726844788f, q_19);
                    }
                }
            }
        }
    }
    return _S897;
}

void write_object_0(uint o_4, const Quat_0 thread* q_20, float3 t_11, float4 color_0, KernelContext_0 thread* kernelContext_132)
{
    float3 _S898 = rotate_0(q_20, float3(1.0f, 0.0f, 0.0f));
    float3 _S899 = rotate_0(q_20, float3(0.0f, 1.0f, 0.0f));
    float3 _S900 = rotate_0(q_20, float3(0.0f, 0.0f, 1.0f));
    uint _S901 = 4U * o_4;
    *(kernelContext_132->objects_0+_S901) = packed_float4(float4(_S898.x, _S899.x, _S900.x, t_11.x)) ;
    *(kernelContext_132->objects_0+(_S901 + 1U)) = packed_float4(float4(_S898.y, _S899.y, _S900.y, t_11.y)) ;
    *(kernelContext_132->objects_0+(_S901 + 2U)) = packed_float4(float4(_S898.z, _S899.z, _S900.z, t_11.z)) ;
    *(kernelContext_132->objects_0+(_S901 + 3U)) = packed_float4(color_0) ;
    return;
}

[[kernel]] void fr_view_chunks(uint3 id_23 [[thread_position_in_grid]], FractureParams_0 constant* params_26 [[buffer(0)]], atomic<uint> device* atom_26 [[buffer(5)]], uint device* work_26 [[buffer(4)]], uint device* sort_26 [[buffer(11)]], packed_float4 device* loads_26 [[buffer(12)]], packed_float4 device* frames_26 [[buffer(6)]], packed_float4 device* bodies_26 [[buffer(7)]], packed_float4 device* chunks_26 [[buffer(1)]], Record_natural_0 device* manifolds_26 [[buffer(10)]], packed_uint4 device* bonds_26 [[buffer(2)]], uint device* args_26 [[buffer(13)]], uint device* info_26 [[buffer(15)]], ScanParams_0 constant* scan_26 [[buffer(14)]], packed_float4 device* parts_26 [[buffer(3)]], packed_float4 device* colliders_26 [[buffer(8)]], packed_uint4 device* collider_info_26 [[buffer(9)]], packed_float4 device* view_chunks_26 [[buffer(17)]], ViewParams_0 constant* view_26 [[buffer(16)]], packed_float4 device* objects_26 [[buffer(18)]], uint device* shot_bodies_26 [[buffer(20)]], float device* lines_26 [[buffer(19)]], packed_float4 device* geometry_26 [[buffer(21)]], packed_float4 device* shots_26 [[buffer(22)]], packed_float4 device* lp_26 [[buffer(24)]], packed_float4 device* ext_27 [[buffer(23)]], packed_float4 device* engine_contacts_26 [[buffer(25)]], CrushParams_0 constant* crush_26 [[buffer(28)]], packed_float4 device* crush_rw_26 [[buffer(27)]], packed_float4 device* crush_tab_26 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_133;
    (&kernelContext_133)->params_0 = params_26;
    (&kernelContext_133)->atom_0 = atom_26;
    (&kernelContext_133)->work_0 = work_26;
    (&kernelContext_133)->sort_0 = sort_26;
    (&kernelContext_133)->loads_0 = loads_26;
    (&kernelContext_133)->frames_0 = frames_26;
    (&kernelContext_133)->bodies_0 = bodies_26;
    (&kernelContext_133)->chunks_0 = chunks_26;
    (&kernelContext_133)->manifolds_0 = manifolds_26;
    (&kernelContext_133)->bonds_0 = bonds_26;
    (&kernelContext_133)->args_0 = args_26;
    (&kernelContext_133)->info_0 = info_26;
    (&kernelContext_133)->scan_0 = scan_26;
    (&kernelContext_133)->parts_0 = parts_26;
    (&kernelContext_133)->colliders_0 = colliders_26;
    (&kernelContext_133)->collider_info_0 = collider_info_26;
    (&kernelContext_133)->view_chunks_0 = view_chunks_26;
    (&kernelContext_133)->view_0 = view_26;
    (&kernelContext_133)->objects_0 = objects_26;
    (&kernelContext_133)->shot_bodies_0 = shot_bodies_26;
    (&kernelContext_133)->lines_0 = lines_26;
    (&kernelContext_133)->geometry_0 = geometry_26;
    (&kernelContext_133)->shots_0 = shots_26;
    (&kernelContext_133)->lp_0 = lp_26;
    (&kernelContext_133)->ext_0 = ext_27;
    (&kernelContext_133)->engine_contacts_0 = engine_contacts_26;
    (&kernelContext_133)->crush_0 = crush_26;
    (&kernelContext_133)->crush_rw_0 = crush_rw_26;
    (&kernelContext_133)->crush_tab_0 = crush_tab_26;
    threadgroup array<uint, int(1024)> g_scan_26;
    (&kernelContext_133)->g_scan_0 = &g_scan_26;
    threadgroup array<float, int(64)> g_il_best_26;
    (&kernelContext_133)->g_il_best_0 = &g_il_best_26;
    threadgroup array<float, int(256)> g_gi_x_26;
    (&kernelContext_133)->g_gi_x_0 = &g_gi_x_26;
    threadgroup array<float, int(256)> g_gi_m_26;
    (&kernelContext_133)->g_gi_m_0 = &g_gi_m_26;
    threadgroup array<uint, int(1280)> g_gi_lo_26;
    (&kernelContext_133)->g_gi_lo_0 = &g_gi_lo_26;
    threadgroup array<uint, int(1280)> g_gi_hi_26;
    (&kernelContext_133)->g_gi_hi_0 = &g_gi_hi_26;
    uint k_26 = id_23.x;
    bool _S902 = live_0(k_26, &kernelContext_133);
    if(!_S902)
    {
        return;
    }
    uint _S903 = 3U * k_26;
    float4 _S904 = float4(*((&kernelContext_133)->view_chunks_0+_S903)) ;
    uint _S905 = (as_type<uint>((_S904.w)));
    if(_S905 == 4294967295U)
    {
        return;
    }
    uint _S906 = body_of_0(k_26, &kernelContext_133);
    uint b_37 = 7U * _S906;
    thread Quat_0 q_21;
    thread float3 origin_5;
    structure_pose_0(_S906, b_37, &q_21, &origin_5, &kernelContext_133);
    uint _S907 = _S903 + 2U;
    float3 base_2 = (float4(*((&kernelContext_133)->view_chunks_0+_S907)) ).xyz;
    bool fixed_0 = ((float4(*((&kernelContext_133)->bodies_0+b_37)) ).w) == 0.0f;
    bool _S908;
    if(((&kernelContext_133)->view_0->mode_0) == 0U)
    {
        _S908 = true;
    }
    else
    {
        _S908 = ((&kernelContext_133)->view_0->mode_0) == 3U;
    }
    float surface_0;
    if(_S908)
    {
        surface_0 = max((float4(*((&kernelContext_133)->view_chunks_0+_S907)) ).w, 1.0f);
    }
    else
    {
        surface_0 = 1.0f;
    }
    float3 color_1;
    if(((&kernelContext_133)->view_0->mode_0) == 1U)
    {
        float _S909 = max(length((float4(*((&kernelContext_133)->bodies_0+(b_37 + 3U))) ).xyz), length((float4(*((&kernelContext_133)->bodies_0+(b_37 + 4U))) ).xyz));
        if(fixed_0)
        {
            color_1 = float3(0.44999998807907104f, 0.44999998807907104f, 0.47999998927116394f);
        }
        else
        {
            if(_S909 > ((&kernelContext_133)->view_0->rest_speed_0))
            {
                color_1 = float3(1.0f, 0.44999998807907104f, 0.11999999731779099f);
            }
            else
            {
                color_1 = float3(0.25f, 0.44999998807907104f, 0.85000002384185791f);
            }
        }
    }
    else
    {
        if(((&kernelContext_133)->view_0->mode_0) == 2U)
        {
            color_1 = slot_color_0(_S906);
        }
        else
        {
            if(((&kernelContext_133)->view_0->mode_0) == 3U)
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
                    color_1 = float3(0.44999998807907104f)  * base_2 + float3(0.55000001192092896f)  * slot_color_0(_S906);
                }
            }
        }
    }
    Quat_0 _S910 = quat_of_0(float4(*((&kernelContext_133)->view_chunks_0+(_S903 + 1U))) );
    thread Quat_0 _S911 = q_21;
    thread Quat_0 _S912 = _S910;
    Quat_0 _S913 = quat_mul_0(&_S911, &_S912);
    thread Quat_0 _S914 = _S913;
    Quat_0 _S915 = normalized_0(&_S914);
    float3 _S916 = _S904.xyz;
    thread Quat_0 _S917 = q_21;
    float3 _S918 = rotate_0(&_S917, _S916);
    float3 _S919 = origin_5 + _S918;
    float4 _S920 = float4(color_1, surface_0);
    thread Quat_0 _S921 = _S915;
    write_object_0(_S905, &_S921, _S919, _S920, &kernelContext_133);
    return;
}

[[kernel]] void fr_view_shots(uint3 id_24 [[thread_position_in_grid]], FractureParams_0 constant* params_27 [[buffer(0)]], atomic<uint> device* atom_27 [[buffer(5)]], uint device* work_27 [[buffer(4)]], uint device* sort_27 [[buffer(11)]], packed_float4 device* loads_27 [[buffer(12)]], packed_float4 device* frames_27 [[buffer(6)]], packed_float4 device* bodies_27 [[buffer(7)]], packed_float4 device* chunks_27 [[buffer(1)]], Record_natural_0 device* manifolds_27 [[buffer(10)]], packed_uint4 device* bonds_27 [[buffer(2)]], uint device* args_27 [[buffer(13)]], uint device* info_27 [[buffer(15)]], ScanParams_0 constant* scan_27 [[buffer(14)]], packed_float4 device* parts_27 [[buffer(3)]], packed_float4 device* colliders_27 [[buffer(8)]], packed_uint4 device* collider_info_27 [[buffer(9)]], packed_float4 device* view_chunks_27 [[buffer(17)]], ViewParams_0 constant* view_27 [[buffer(16)]], packed_float4 device* objects_27 [[buffer(18)]], uint device* shot_bodies_27 [[buffer(20)]], float device* lines_27 [[buffer(19)]], packed_float4 device* geometry_27 [[buffer(21)]], packed_float4 device* shots_27 [[buffer(22)]], packed_float4 device* lp_27 [[buffer(24)]], packed_float4 device* ext_28 [[buffer(23)]], packed_float4 device* engine_contacts_27 [[buffer(25)]], CrushParams_0 constant* crush_27 [[buffer(28)]], packed_float4 device* crush_rw_27 [[buffer(27)]], packed_float4 device* crush_tab_27 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_134;
    (&kernelContext_134)->params_0 = params_27;
    (&kernelContext_134)->atom_0 = atom_27;
    (&kernelContext_134)->work_0 = work_27;
    (&kernelContext_134)->sort_0 = sort_27;
    (&kernelContext_134)->loads_0 = loads_27;
    (&kernelContext_134)->frames_0 = frames_27;
    (&kernelContext_134)->bodies_0 = bodies_27;
    (&kernelContext_134)->chunks_0 = chunks_27;
    (&kernelContext_134)->manifolds_0 = manifolds_27;
    (&kernelContext_134)->bonds_0 = bonds_27;
    (&kernelContext_134)->args_0 = args_27;
    (&kernelContext_134)->info_0 = info_27;
    (&kernelContext_134)->scan_0 = scan_27;
    (&kernelContext_134)->parts_0 = parts_27;
    (&kernelContext_134)->colliders_0 = colliders_27;
    (&kernelContext_134)->collider_info_0 = collider_info_27;
    (&kernelContext_134)->view_chunks_0 = view_chunks_27;
    (&kernelContext_134)->view_0 = view_27;
    (&kernelContext_134)->objects_0 = objects_27;
    (&kernelContext_134)->shot_bodies_0 = shot_bodies_27;
    (&kernelContext_134)->lines_0 = lines_27;
    (&kernelContext_134)->geometry_0 = geometry_27;
    (&kernelContext_134)->shots_0 = shots_27;
    (&kernelContext_134)->lp_0 = lp_27;
    (&kernelContext_134)->ext_0 = ext_28;
    (&kernelContext_134)->engine_contacts_0 = engine_contacts_27;
    (&kernelContext_134)->crush_0 = crush_27;
    (&kernelContext_134)->crush_rw_0 = crush_rw_27;
    (&kernelContext_134)->crush_tab_0 = crush_tab_27;
    threadgroup array<uint, int(1024)> g_scan_27;
    (&kernelContext_134)->g_scan_0 = &g_scan_27;
    threadgroup array<float, int(64)> g_il_best_27;
    (&kernelContext_134)->g_il_best_0 = &g_il_best_27;
    threadgroup array<float, int(256)> g_gi_x_27;
    (&kernelContext_134)->g_gi_x_0 = &g_gi_x_27;
    threadgroup array<float, int(256)> g_gi_m_27;
    (&kernelContext_134)->g_gi_m_0 = &g_gi_m_27;
    threadgroup array<uint, int(1280)> g_gi_lo_27;
    (&kernelContext_134)->g_gi_lo_0 = &g_gi_lo_27;
    threadgroup array<uint, int(1280)> g_gi_hi_27;
    (&kernelContext_134)->g_gi_hi_0 = &g_gi_hi_27;
    uint i_14 = id_24.x;
    if(i_14 >= (view_27->shot_count_1))
    {
        return;
    }
    uint b_38 = 7U * (&kernelContext_134)->shot_bodies_0[i_14];
    uint o_5 = (&kernelContext_134)->view_0->impactor_base_0 + i_14;
    if(((float4(*((&kernelContext_134)->bodies_0+b_38)) ).w) == 0.0f)
    {
        uint w_5 = 0U;
        for(;;)
        {
            if(w_5 < 4U)
            {
            }
            else
            {
                break;
            }
            *((&kernelContext_134)->objects_0+(4U * o_5 + w_5)) = packed_float4(float4(0.0f) ) ;
            w_5 = w_5 + 1U;
        }
        return;
    }
    thread Quat_0 _S922 = quat_of_0(float4(*((&kernelContext_134)->bodies_0+(b_38 + 1U))) );
    Quat_0 _S923 = rot_from_rubble_0(&_S922);
    float3 _S924 = from_rubble_0((float4(*((&kernelContext_134)->bodies_0+b_38)) ).xyz);
    float4 _S925 = float4(0.30000001192092896f, 0.31000000238418579f, 0.34000000357627869f, 4.0f);
    thread Quat_0 _S926 = _S923;
    write_object_0(o_5, &_S926, _S924, _S925, &kernelContext_134);
    return;
}

float3 chunk_world_0(uint k_27, KernelContext_0 thread* kernelContext_135)
{
    uint _S927 = body_of_0(k_27, kernelContext_135);
    thread Quat_0 q_22;
    thread float3 origin_6;
    structure_pose_0(_S927, 7U * _S927, &q_22, &origin_6, kernelContext_135);
    float3 _S928 = (float4(*(kernelContext_135->view_chunks_0+3U * k_27)) ).xyz;
    thread Quat_0 _S929 = q_22;
    float3 _S930 = rotate_0(&_S929, _S928);
    return origin_6 + _S930;
}

void write_line_vertex_0(uint v_15, float3 p_14, KernelContext_0 thread* kernelContext_136)
{
    uint _S931 = 7U * v_15;
    *(kernelContext_136->lines_0+_S931) = p_14.x;
    *(kernelContext_136->lines_0+(_S931 + 1U)) = p_14.y;
    *(kernelContext_136->lines_0+(_S931 + 2U)) = p_14.z;
    *(kernelContext_136->lines_0+(_S931 + 3U)) = 1.0f;
    *(kernelContext_136->lines_0+(_S931 + 4U)) = 0.86000001430511475f;
    *(kernelContext_136->lines_0+(_S931 + 5U)) = 0.25f;
    *(kernelContext_136->lines_0+(_S931 + 6U)) = 1.0f;
    return;
}

[[kernel]] void fr_view_bonds(uint3 id_25 [[thread_position_in_grid]], FractureParams_0 constant* params_28 [[buffer(0)]], atomic<uint> device* atom_28 [[buffer(5)]], uint device* work_28 [[buffer(4)]], uint device* sort_28 [[buffer(11)]], packed_float4 device* loads_28 [[buffer(12)]], packed_float4 device* frames_28 [[buffer(6)]], packed_float4 device* bodies_28 [[buffer(7)]], packed_float4 device* chunks_28 [[buffer(1)]], Record_natural_0 device* manifolds_28 [[buffer(10)]], packed_uint4 device* bonds_28 [[buffer(2)]], uint device* args_28 [[buffer(13)]], uint device* info_28 [[buffer(15)]], ScanParams_0 constant* scan_28 [[buffer(14)]], packed_float4 device* parts_28 [[buffer(3)]], packed_float4 device* colliders_28 [[buffer(8)]], packed_uint4 device* collider_info_28 [[buffer(9)]], packed_float4 device* view_chunks_28 [[buffer(17)]], ViewParams_0 constant* view_28 [[buffer(16)]], packed_float4 device* objects_28 [[buffer(18)]], uint device* shot_bodies_28 [[buffer(20)]], float device* lines_28 [[buffer(19)]], packed_float4 device* geometry_28 [[buffer(21)]], packed_float4 device* shots_28 [[buffer(22)]], packed_float4 device* lp_28 [[buffer(24)]], packed_float4 device* ext_29 [[buffer(23)]], packed_float4 device* engine_contacts_28 [[buffer(25)]], CrushParams_0 constant* crush_28 [[buffer(28)]], packed_float4 device* crush_rw_28 [[buffer(27)]], packed_float4 device* crush_tab_28 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_137;
    (&kernelContext_137)->params_0 = params_28;
    (&kernelContext_137)->atom_0 = atom_28;
    (&kernelContext_137)->work_0 = work_28;
    (&kernelContext_137)->sort_0 = sort_28;
    (&kernelContext_137)->loads_0 = loads_28;
    (&kernelContext_137)->frames_0 = frames_28;
    (&kernelContext_137)->bodies_0 = bodies_28;
    (&kernelContext_137)->chunks_0 = chunks_28;
    (&kernelContext_137)->manifolds_0 = manifolds_28;
    (&kernelContext_137)->bonds_0 = bonds_28;
    (&kernelContext_137)->args_0 = args_28;
    (&kernelContext_137)->info_0 = info_28;
    (&kernelContext_137)->scan_0 = scan_28;
    (&kernelContext_137)->parts_0 = parts_28;
    (&kernelContext_137)->colliders_0 = colliders_28;
    (&kernelContext_137)->collider_info_0 = collider_info_28;
    (&kernelContext_137)->view_chunks_0 = view_chunks_28;
    (&kernelContext_137)->view_0 = view_28;
    (&kernelContext_137)->objects_0 = objects_28;
    (&kernelContext_137)->shot_bodies_0 = shot_bodies_28;
    (&kernelContext_137)->lines_0 = lines_28;
    (&kernelContext_137)->geometry_0 = geometry_28;
    (&kernelContext_137)->shots_0 = shots_28;
    (&kernelContext_137)->lp_0 = lp_28;
    (&kernelContext_137)->ext_0 = ext_29;
    (&kernelContext_137)->engine_contacts_0 = engine_contacts_28;
    (&kernelContext_137)->crush_0 = crush_28;
    (&kernelContext_137)->crush_rw_0 = crush_rw_28;
    (&kernelContext_137)->crush_tab_0 = crush_tab_28;
    threadgroup array<uint, int(1024)> g_scan_28;
    (&kernelContext_137)->g_scan_0 = &g_scan_28;
    threadgroup array<float, int(64)> g_il_best_28;
    (&kernelContext_137)->g_il_best_0 = &g_il_best_28;
    threadgroup array<float, int(256)> g_gi_x_28;
    (&kernelContext_137)->g_gi_x_0 = &g_gi_x_28;
    threadgroup array<float, int(256)> g_gi_m_28;
    (&kernelContext_137)->g_gi_m_0 = &g_gi_m_28;
    threadgroup array<uint, int(1280)> g_gi_lo_28;
    (&kernelContext_137)->g_gi_lo_0 = &g_gi_lo_28;
    threadgroup array<uint, int(1280)> g_gi_hi_28;
    (&kernelContext_137)->g_gi_hi_0 = &g_gi_hi_28;
    uint i_15 = id_25.x;
    if(i_15 >= (params_28->bond_used_0))
    {
        return;
    }
    uint4 _S932 = uint4(*((&kernelContext_137)->bonds_0+i_15)) ;
    float3 _S933 = chunk_world_0(_S932.x, &kernelContext_137);
    uint _S934 = w_alive_0(&kernelContext_137);
    float3 b_39;
    if((*((&kernelContext_137)->work_0+(_S934 + i_15))) != 0U)
    {
        float3 _S935 = chunk_world_0(_S932.y, &kernelContext_137);
        b_39 = _S935;
    }
    else
    {
        b_39 = _S933;
    }
    uint _S936 = 2U * i_15;
    write_line_vertex_0(_S936, _S933, &kernelContext_137);
    write_line_vertex_0(_S936 + 1U, b_39, &kernelContext_137);
    return;
}

[[kernel]] void fr_strike_reset(uint3 id_26 [[thread_position_in_grid]], FractureParams_0 constant* params_29 [[buffer(0)]], atomic<uint> device* atom_29 [[buffer(5)]], uint device* work_29 [[buffer(4)]], uint device* sort_29 [[buffer(11)]], packed_float4 device* loads_29 [[buffer(12)]], packed_float4 device* frames_29 [[buffer(6)]], packed_float4 device* bodies_29 [[buffer(7)]], packed_float4 device* chunks_29 [[buffer(1)]], Record_natural_0 device* manifolds_29 [[buffer(10)]], packed_uint4 device* bonds_29 [[buffer(2)]], uint device* args_29 [[buffer(13)]], uint device* info_29 [[buffer(15)]], ScanParams_0 constant* scan_29 [[buffer(14)]], packed_float4 device* parts_29 [[buffer(3)]], packed_float4 device* colliders_29 [[buffer(8)]], packed_uint4 device* collider_info_29 [[buffer(9)]], packed_float4 device* view_chunks_29 [[buffer(17)]], ViewParams_0 constant* view_29 [[buffer(16)]], packed_float4 device* objects_29 [[buffer(18)]], uint device* shot_bodies_29 [[buffer(20)]], float device* lines_29 [[buffer(19)]], packed_float4 device* geometry_29 [[buffer(21)]], packed_float4 device* shots_29 [[buffer(22)]], packed_float4 device* lp_29 [[buffer(24)]], packed_float4 device* ext_30 [[buffer(23)]], packed_float4 device* engine_contacts_29 [[buffer(25)]], CrushParams_0 constant* crush_29 [[buffer(28)]], packed_float4 device* crush_rw_29 [[buffer(27)]], packed_float4 device* crush_tab_29 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_138;
    (&kernelContext_138)->params_0 = params_29;
    (&kernelContext_138)->atom_0 = atom_29;
    (&kernelContext_138)->work_0 = work_29;
    (&kernelContext_138)->sort_0 = sort_29;
    (&kernelContext_138)->loads_0 = loads_29;
    (&kernelContext_138)->frames_0 = frames_29;
    (&kernelContext_138)->bodies_0 = bodies_29;
    (&kernelContext_138)->chunks_0 = chunks_29;
    (&kernelContext_138)->manifolds_0 = manifolds_29;
    (&kernelContext_138)->bonds_0 = bonds_29;
    (&kernelContext_138)->args_0 = args_29;
    (&kernelContext_138)->info_0 = info_29;
    (&kernelContext_138)->scan_0 = scan_29;
    (&kernelContext_138)->parts_0 = parts_29;
    (&kernelContext_138)->colliders_0 = colliders_29;
    (&kernelContext_138)->collider_info_0 = collider_info_29;
    (&kernelContext_138)->view_chunks_0 = view_chunks_29;
    (&kernelContext_138)->view_0 = view_29;
    (&kernelContext_138)->objects_0 = objects_29;
    (&kernelContext_138)->shot_bodies_0 = shot_bodies_29;
    (&kernelContext_138)->lines_0 = lines_29;
    (&kernelContext_138)->geometry_0 = geometry_29;
    (&kernelContext_138)->shots_0 = shots_29;
    (&kernelContext_138)->lp_0 = lp_29;
    (&kernelContext_138)->ext_0 = ext_30;
    (&kernelContext_138)->engine_contacts_0 = engine_contacts_29;
    (&kernelContext_138)->crush_0 = crush_29;
    (&kernelContext_138)->crush_rw_0 = crush_rw_29;
    (&kernelContext_138)->crush_tab_0 = crush_tab_29;
    threadgroup array<uint, int(1024)> g_scan_29;
    (&kernelContext_138)->g_scan_0 = &g_scan_29;
    threadgroup array<float, int(64)> g_il_best_29;
    (&kernelContext_138)->g_il_best_0 = &g_il_best_29;
    threadgroup array<float, int(256)> g_gi_x_29;
    (&kernelContext_138)->g_gi_x_0 = &g_gi_x_29;
    threadgroup array<float, int(256)> g_gi_m_29;
    (&kernelContext_138)->g_gi_m_0 = &g_gi_m_29;
    threadgroup array<uint, int(1280)> g_gi_lo_29;
    (&kernelContext_138)->g_gi_lo_0 = &g_gi_lo_29;
    threadgroup array<uint, int(1280)> g_gi_hi_29;
    (&kernelContext_138)->g_gi_hi_0 = &g_gi_hi_29;
    uint b_40 = id_26.x;
    if(b_40 >= (params_29->body_count_0))
    {
        return;
    }
    uint _S937 = a_strike_0(&kernelContext_138);
    uint at_13 = _S937 + 9U * b_40;
    uint w_6 = 0U;
    for(;;)
    {
        if(w_6 < 3U)
        {
        }
        else
        {
            break;
        }
        atomic_store_explicit((&kernelContext_138)->atom_0+(at_13 + w_6), 4294967295U, memory_order_relaxed);
        atomic_store_explicit((&kernelContext_138)->atom_0+(at_13 + 3U + w_6), 0U, memory_order_relaxed);
        w_6 = w_6 + 1U;
    }
    atomic_store_explicit((&kernelContext_138)->atom_0+(at_13 + 6U), 2139095040U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_138)->atom_0+(at_13 + 7U), 2139095040U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_138)->atom_0+(at_13 + 8U), 4294967295U, memory_order_relaxed);
    uint _S938 = strike_at_0(b_40, &kernelContext_138);
    (*((&kernelContext_138)->frames_0+_S938))[int(3)] = 0.0f;
    return;
}

uint ordered_0(float f_9)
{
    uint u_7 = (as_type<uint>((f_9)));
    uint _S939;
    if((u_7 & 2147483648U) != 0U)
    {
        _S939 = ~u_7;
    }
    else
    {
        _S939 = u_7 | 2147483648U;
    }
    return _S939;
}

[[kernel]] void fr_strike_bounds(uint3 id_27 [[thread_position_in_grid]], FractureParams_0 constant* params_30 [[buffer(0)]], atomic<uint> device* atom_30 [[buffer(5)]], uint device* work_30 [[buffer(4)]], uint device* sort_30 [[buffer(11)]], packed_float4 device* loads_30 [[buffer(12)]], packed_float4 device* frames_30 [[buffer(6)]], packed_float4 device* bodies_30 [[buffer(7)]], packed_float4 device* chunks_30 [[buffer(1)]], Record_natural_0 device* manifolds_30 [[buffer(10)]], packed_uint4 device* bonds_30 [[buffer(2)]], uint device* args_30 [[buffer(13)]], uint device* info_30 [[buffer(15)]], ScanParams_0 constant* scan_30 [[buffer(14)]], packed_float4 device* parts_30 [[buffer(3)]], packed_float4 device* colliders_30 [[buffer(8)]], packed_uint4 device* collider_info_30 [[buffer(9)]], packed_float4 device* view_chunks_30 [[buffer(17)]], ViewParams_0 constant* view_30 [[buffer(16)]], packed_float4 device* objects_30 [[buffer(18)]], uint device* shot_bodies_30 [[buffer(20)]], float device* lines_30 [[buffer(19)]], packed_float4 device* geometry_30 [[buffer(21)]], packed_float4 device* shots_30 [[buffer(22)]], packed_float4 device* lp_30 [[buffer(24)]], packed_float4 device* ext_31 [[buffer(23)]], packed_float4 device* engine_contacts_30 [[buffer(25)]], CrushParams_0 constant* crush_30 [[buffer(28)]], packed_float4 device* crush_rw_30 [[buffer(27)]], packed_float4 device* crush_tab_30 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_139;
    (&kernelContext_139)->params_0 = params_30;
    (&kernelContext_139)->atom_0 = atom_30;
    (&kernelContext_139)->work_0 = work_30;
    (&kernelContext_139)->sort_0 = sort_30;
    (&kernelContext_139)->loads_0 = loads_30;
    (&kernelContext_139)->frames_0 = frames_30;
    (&kernelContext_139)->bodies_0 = bodies_30;
    (&kernelContext_139)->chunks_0 = chunks_30;
    (&kernelContext_139)->manifolds_0 = manifolds_30;
    (&kernelContext_139)->bonds_0 = bonds_30;
    (&kernelContext_139)->args_0 = args_30;
    (&kernelContext_139)->info_0 = info_30;
    (&kernelContext_139)->scan_0 = scan_30;
    (&kernelContext_139)->parts_0 = parts_30;
    (&kernelContext_139)->colliders_0 = colliders_30;
    (&kernelContext_139)->collider_info_0 = collider_info_30;
    (&kernelContext_139)->view_chunks_0 = view_chunks_30;
    (&kernelContext_139)->view_0 = view_30;
    (&kernelContext_139)->objects_0 = objects_30;
    (&kernelContext_139)->shot_bodies_0 = shot_bodies_30;
    (&kernelContext_139)->lines_0 = lines_30;
    (&kernelContext_139)->geometry_0 = geometry_30;
    (&kernelContext_139)->shots_0 = shots_30;
    (&kernelContext_139)->lp_0 = lp_30;
    (&kernelContext_139)->ext_0 = ext_31;
    (&kernelContext_139)->engine_contacts_0 = engine_contacts_30;
    (&kernelContext_139)->crush_0 = crush_30;
    (&kernelContext_139)->crush_rw_0 = crush_rw_30;
    (&kernelContext_139)->crush_tab_0 = crush_tab_30;
    threadgroup array<uint, int(1024)> g_scan_30;
    (&kernelContext_139)->g_scan_0 = &g_scan_30;
    threadgroup array<float, int(64)> g_il_best_30;
    (&kernelContext_139)->g_il_best_0 = &g_il_best_30;
    threadgroup array<float, int(256)> g_gi_x_30;
    (&kernelContext_139)->g_gi_x_0 = &g_gi_x_30;
    threadgroup array<float, int(256)> g_gi_m_30;
    (&kernelContext_139)->g_gi_m_0 = &g_gi_m_30;
    threadgroup array<uint, int(1280)> g_gi_lo_30;
    (&kernelContext_139)->g_gi_lo_0 = &g_gi_lo_30;
    threadgroup array<uint, int(1280)> g_gi_hi_30;
    (&kernelContext_139)->g_gi_hi_0 = &g_gi_hi_30;
    uint k_28 = id_27.x;
    bool _S940 = live_0(k_28, &kernelContext_139);
    bool _S941;
    if(!_S940)
    {
        _S941 = true;
    }
    else
    {
        _S941 = ((&kernelContext_139)->params_0->shot_count_0) == 0U;
    }
    if(_S941)
    {
        return;
    }
    thread Quat_0 q_23;
    float3 _S942 = chunk_box_world_0(k_28, &q_23, &kernelContext_139);
    float _S943 = (float4(*((&kernelContext_139)->geometry_0+3U * k_28)) ).w;
    uint _S944 = a_strike_0(&kernelContext_139);
    uint _S945 = body_of_0(k_28, &kernelContext_139);
    uint _S946 = _S944 + 9U * _S945;
    uint ax_1 = 0U;
    for(;;)
    {
        if(ax_1 < 3U)
        {
        }
        else
        {
            break;
        }
        uint _S947 = ax_1;
        uint _S948 = atomic_fetch_min_explicit((&kernelContext_139)->atom_0+(_S946 + ax_1), ordered_0(_S942[ax_1] - _S943), memory_order_relaxed);
        uint _S949 = atomic_fetch_max_explicit((&kernelContext_139)->atom_0+(_S946 + 3U + ax_1), ordered_0(_S942[_S947] + _S943), memory_order_relaxed);
        ax_1 = ax_1 + 1U;
    }
    return;
}

float unordered_0(uint u_8)
{
    uint _S950;
    if((u_8 & 2147483648U) != 0U)
    {
        _S950 = u_8 & 2147483647U;
    }
    else
    {
        _S950 = ~u_8;
    }
    return (as_type<float>((_S950)));
}

void shot_motion_0(uint k_29, float3 thread* c_19, float3 thread* vs_0, Quat_0 thread* q_24, KernelContext_0 thread* kernelContext_140)
{
    uint _S951 = 5U * k_29;
    uint slot_6 = (as_type<uint>(((float4(*(kernelContext_140->shots_0+_S951)) ).x)));
    uint sb_1 = 7U * slot_6;
    *c_19 = from_rubble_0((float4(*(kernelContext_140->bodies_0+sb_1)) ).xyz);
    *vs_0 = from_rubble_0((float4(*(kernelContext_140->bodies_0+(sb_1 + 3U))) ).xyz);
    uint _S952 = sb_1 + 1U;
    thread Quat_0 _S953 = quat_of_0(float4(*(kernelContext_140->bodies_0+_S952)) );
    Quat_0 _S954 = rot_from_rubble_0(&_S953);
    *q_24 = _S954;
    float4 _S955 = float4(*(kernelContext_140->shots_0+(_S951 + 2U))) ;
    float _S956 = _S955.w;
    if(_S956 == 0.0f)
    {
        return;
    }
    float3 p_15;
    if(_S956 == 1.0f)
    {
        thread Quat_0 qs_0;
        thread float3 os_0;
        structure_pose_0(slot_6, sb_1, &qs_0, &os_0, kernelContext_140);
        float3 _S957 = _S955.xyz;
        thread Quat_0 _S958 = qs_0;
        float3 _S959 = rotate_0(&_S958, _S957);
        p_15 = os_0 + _S959;
    }
    else
    {
        Quat_0 qb_0 = quat_of_0(float4(*(kernelContext_140->bodies_0+_S952)) );
        float3 _S960 = (float4(*(kernelContext_140->bodies_0+sb_1)) ).xyz;
        float3 _S961 = _S955.xyz;
        thread Quat_0 _S962 = qb_0;
        float3 _S963 = rotate_0(&_S962, _S961);
        float3 _S964 = from_rubble_0(_S960 + _S963);
        Quat_0 _S965 = quat_of_0(float4(*(kernelContext_140->shots_0+(_S951 + 3U))) );
        thread Quat_0 _S966 = qb_0;
        thread Quat_0 _S967 = _S965;
        Quat_0 _S968 = quat_mul_0(&_S966, &_S967);
        thread Quat_0 _S969 = _S968;
        Quat_0 _S970 = rot_from_rubble_0(&_S969);
        thread Quat_0 _S971 = _S970;
        Quat_0 _S972 = normalized_0(&_S971);
        *q_24 = _S972;
        p_15 = _S964;
    }
    *vs_0 = *vs_0 + cross(from_rubble_0((float4(*(kernelContext_140->bodies_0+(sb_1 + 4U))) ).xyz), p_15 - *c_19);
    *c_19 = p_15;
    return;
}

[[kernel]] void fr_strike_find(uint3 id_28 [[thread_position_in_grid]], FractureParams_0 constant* params_31 [[buffer(0)]], atomic<uint> device* atom_31 [[buffer(5)]], uint device* work_31 [[buffer(4)]], uint device* sort_31 [[buffer(11)]], packed_float4 device* loads_31 [[buffer(12)]], packed_float4 device* frames_31 [[buffer(6)]], packed_float4 device* bodies_31 [[buffer(7)]], packed_float4 device* chunks_31 [[buffer(1)]], Record_natural_0 device* manifolds_31 [[buffer(10)]], packed_uint4 device* bonds_31 [[buffer(2)]], uint device* args_31 [[buffer(13)]], uint device* info_31 [[buffer(15)]], ScanParams_0 constant* scan_31 [[buffer(14)]], packed_float4 device* parts_31 [[buffer(3)]], packed_float4 device* colliders_31 [[buffer(8)]], packed_uint4 device* collider_info_31 [[buffer(9)]], packed_float4 device* view_chunks_31 [[buffer(17)]], ViewParams_0 constant* view_31 [[buffer(16)]], packed_float4 device* objects_31 [[buffer(18)]], uint device* shot_bodies_31 [[buffer(20)]], float device* lines_31 [[buffer(19)]], packed_float4 device* geometry_31 [[buffer(21)]], packed_float4 device* shots_31 [[buffer(22)]], packed_float4 device* lp_31 [[buffer(24)]], packed_float4 device* ext_32 [[buffer(23)]], packed_float4 device* engine_contacts_31 [[buffer(25)]], CrushParams_0 constant* crush_31 [[buffer(28)]], packed_float4 device* crush_rw_31 [[buffer(27)]], packed_float4 device* crush_tab_31 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_141;
    (&kernelContext_141)->params_0 = params_31;
    (&kernelContext_141)->atom_0 = atom_31;
    (&kernelContext_141)->work_0 = work_31;
    (&kernelContext_141)->sort_0 = sort_31;
    (&kernelContext_141)->loads_0 = loads_31;
    (&kernelContext_141)->frames_0 = frames_31;
    (&kernelContext_141)->bodies_0 = bodies_31;
    (&kernelContext_141)->chunks_0 = chunks_31;
    (&kernelContext_141)->manifolds_0 = manifolds_31;
    (&kernelContext_141)->bonds_0 = bonds_31;
    (&kernelContext_141)->args_0 = args_31;
    (&kernelContext_141)->info_0 = info_31;
    (&kernelContext_141)->scan_0 = scan_31;
    (&kernelContext_141)->parts_0 = parts_31;
    (&kernelContext_141)->colliders_0 = colliders_31;
    (&kernelContext_141)->collider_info_0 = collider_info_31;
    (&kernelContext_141)->view_chunks_0 = view_chunks_31;
    (&kernelContext_141)->view_0 = view_31;
    (&kernelContext_141)->objects_0 = objects_31;
    (&kernelContext_141)->shot_bodies_0 = shot_bodies_31;
    (&kernelContext_141)->lines_0 = lines_31;
    (&kernelContext_141)->geometry_0 = geometry_31;
    (&kernelContext_141)->shots_0 = shots_31;
    (&kernelContext_141)->lp_0 = lp_31;
    (&kernelContext_141)->ext_0 = ext_32;
    (&kernelContext_141)->engine_contacts_0 = engine_contacts_31;
    (&kernelContext_141)->crush_0 = crush_31;
    (&kernelContext_141)->crush_rw_0 = crush_rw_31;
    (&kernelContext_141)->crush_tab_0 = crush_tab_31;
    threadgroup array<uint, int(1024)> g_scan_31;
    (&kernelContext_141)->g_scan_0 = &g_scan_31;
    threadgroup array<float, int(64)> g_il_best_31;
    (&kernelContext_141)->g_il_best_0 = &g_il_best_31;
    threadgroup array<float, int(256)> g_gi_x_31;
    (&kernelContext_141)->g_gi_x_0 = &g_gi_x_31;
    threadgroup array<float, int(256)> g_gi_m_31;
    (&kernelContext_141)->g_gi_m_0 = &g_gi_m_31;
    threadgroup array<uint, int(1280)> g_gi_lo_31;
    (&kernelContext_141)->g_gi_lo_0 = &g_gi_lo_31;
    threadgroup array<uint, int(1280)> g_gi_hi_31;
    (&kernelContext_141)->g_gi_hi_0 = &g_gi_hi_31;
    uint b_41 = id_28.x;
    bool _S973;
    if(b_41 >= (params_31->body_count_0))
    {
        _S973 = true;
    }
    else
    {
        _S973 = ((&kernelContext_141)->params_0->shot_count_0) == 0U;
    }
    if(_S973)
    {
        return;
    }
    uint _S974 = a_strike_0(&kernelContext_141);
    uint at_14 = _S974 + 9U * b_41;
    uint _S975 = atomic_load_explicit((&kernelContext_141)->atom_0+at_14, memory_order_relaxed);
    if(_S975 == 4294967295U)
    {
        return;
    }
    uint _S976 = atomic_load_explicit((&kernelContext_141)->atom_0+at_14, memory_order_relaxed);
    float _S977 = unordered_0(_S976);
    uint _S978 = atomic_load_explicit((&kernelContext_141)->atom_0+(at_14 + 1U), memory_order_relaxed);
    float _S979 = unordered_0(_S978);
    uint _S980 = atomic_load_explicit((&kernelContext_141)->atom_0+(at_14 + 2U), memory_order_relaxed);
    float3 _S981 = float3(_S977, _S979, unordered_0(_S980));
    uint _S982 = atomic_load_explicit((&kernelContext_141)->atom_0+(at_14 + 3U), memory_order_relaxed);
    float _S983 = unordered_0(_S982);
    uint _S984 = atomic_load_explicit((&kernelContext_141)->atom_0+(at_14 + 4U), memory_order_relaxed);
    float _S985 = unordered_0(_S984);
    uint _S986 = atomic_load_explicit((&kernelContext_141)->atom_0+(at_14 + 5U), memory_order_relaxed);
    float3 _S987 = float3(_S983, _S985, unordered_0(_S986));
    float3 _S988 = from_rubble_0((float4(*((&kernelContext_141)->bodies_0+(7U * b_41 + 3U))) ).xyz);
    float _S989 = float_bits_0(2139095040U);
    uint k_30 = 0U;
    for(;;)
    {
        if(k_30 < ((&kernelContext_141)->params_0->shot_count_0))
        {
        }
        else
        {
            break;
        }
        float4 _S990 = float4(*((&kernelContext_141)->shots_0+5U * k_30)) ;
        uint slot_7 = (as_type<uint>((_S990.x)));
        if(((float4(*((&kernelContext_141)->bodies_0+7U * slot_7)) ).w) == 0.0f)
        {
            _S973 = true;
        }
        else
        {
            _S973 = slot_7 == b_41;
        }
        if(_S973)
        {
            k_30 = k_30 + 1U;
            continue;
        }
        thread float3 c_20;
        thread float3 vs_1;
        thread Quat_0 qs_1;
        shot_motion_0(k_30, &c_20, &vs_1, &qs_1, &kernelContext_141);
        float3 rel_2 = vs_1 - _S988;
        if(!((length(rel_2)) > ((&kernelContext_141)->params_0->strike_speed_0)))
        {
            k_30 = k_30 + 1U;
            continue;
        }
        float3 _S991 = float3(_S990.y) ;
        float3 _S992 = _S981 - _S991;
        float3 _S993 = _S987 + _S991;
        float _S994 = (&kernelContext_141)->params_0->dt_0;
        float t0_1 = 0.0f;
        float t1_1 = _S994;
        uint ax_2 = 0U;
        for(;;)
        {
            if(ax_2 < 3U)
            {
            }
            else
            {
                break;
            }
            uint _S995 = ax_2;
            if((abs(rel_2[ax_2])) < 9.999999960041972e-13f)
            {
                bool _S996;
                if((c_20[ax_2]) < (_S992[ax_2]))
                {
                    _S996 = true;
                }
                else
                {
                    _S996 = (c_20[ax_2]) > (_S993[ax_2]);
                }
                float t0_2;
                if(_S996)
                {
                    t0_2 = _S989;
                }
                else
                {
                    t0_2 = t0_1;
                }
                t0_1 = t0_2;
                ax_2 = ax_2 + 1U;
                continue;
            }
            float ta_1 = (_S992[ax_2] - c_20[ax_2]) / rel_2[_S995];
            float tb_1 = (_S993[ax_2] - c_20[ax_2]) / rel_2[_S995];
            float _S997 = min(t1_1, max(ta_1, tb_1));
            t0_1 = max(t0_1, min(ta_1, tb_1));
            t1_1 = _S997;
            ax_2 = ax_2 + 1U;
        }
        if(t0_1 <= t1_1)
        {
            uint _S998 = strike_at_0(b_41, &kernelContext_141);
            *((&kernelContext_141)->frames_0+_S998) = packed_float4(float4(c_20, float(k_30 + 1U))) ;
            *((&kernelContext_141)->frames_0+(_S998 + 1U)) = packed_float4(float4(rel_2, t0_1)) ;
            uint _S999 = a_counters_1(&kernelContext_141);
            uint _S1000 = atomic_fetch_add_explicit((&kernelContext_141)->atom_0+(_S999 + 23U), 1U, memory_order_relaxed);
            return;
        }
        k_30 = k_30 + 1U;
    }
    return;
}

[[kernel]] void fr_strike_gate(uint3 id_29 [[thread_position_in_grid]], FractureParams_0 constant* params_32 [[buffer(0)]], atomic<uint> device* atom_32 [[buffer(5)]], uint device* work_32 [[buffer(4)]], uint device* sort_32 [[buffer(11)]], packed_float4 device* loads_32 [[buffer(12)]], packed_float4 device* frames_32 [[buffer(6)]], packed_float4 device* bodies_32 [[buffer(7)]], packed_float4 device* chunks_32 [[buffer(1)]], Record_natural_0 device* manifolds_32 [[buffer(10)]], packed_uint4 device* bonds_32 [[buffer(2)]], uint device* args_32 [[buffer(13)]], uint device* info_32 [[buffer(15)]], ScanParams_0 constant* scan_32 [[buffer(14)]], packed_float4 device* parts_32 [[buffer(3)]], packed_float4 device* colliders_32 [[buffer(8)]], packed_uint4 device* collider_info_32 [[buffer(9)]], packed_float4 device* view_chunks_32 [[buffer(17)]], ViewParams_0 constant* view_32 [[buffer(16)]], packed_float4 device* objects_32 [[buffer(18)]], uint device* shot_bodies_32 [[buffer(20)]], float device* lines_32 [[buffer(19)]], packed_float4 device* geometry_32 [[buffer(21)]], packed_float4 device* shots_32 [[buffer(22)]], packed_float4 device* lp_32 [[buffer(24)]], packed_float4 device* ext_33 [[buffer(23)]], packed_float4 device* engine_contacts_32 [[buffer(25)]], CrushParams_0 constant* crush_32 [[buffer(28)]], packed_float4 device* crush_rw_32 [[buffer(27)]], packed_float4 device* crush_tab_32 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_142;
    (&kernelContext_142)->params_0 = params_32;
    (&kernelContext_142)->atom_0 = atom_32;
    (&kernelContext_142)->work_0 = work_32;
    (&kernelContext_142)->sort_0 = sort_32;
    (&kernelContext_142)->loads_0 = loads_32;
    (&kernelContext_142)->frames_0 = frames_32;
    (&kernelContext_142)->bodies_0 = bodies_32;
    (&kernelContext_142)->chunks_0 = chunks_32;
    (&kernelContext_142)->manifolds_0 = manifolds_32;
    (&kernelContext_142)->bonds_0 = bonds_32;
    (&kernelContext_142)->args_0 = args_32;
    (&kernelContext_142)->info_0 = info_32;
    (&kernelContext_142)->scan_0 = scan_32;
    (&kernelContext_142)->parts_0 = parts_32;
    (&kernelContext_142)->colliders_0 = colliders_32;
    (&kernelContext_142)->collider_info_0 = collider_info_32;
    (&kernelContext_142)->view_chunks_0 = view_chunks_32;
    (&kernelContext_142)->view_0 = view_32;
    (&kernelContext_142)->objects_0 = objects_32;
    (&kernelContext_142)->shot_bodies_0 = shot_bodies_32;
    (&kernelContext_142)->lines_0 = lines_32;
    (&kernelContext_142)->geometry_0 = geometry_32;
    (&kernelContext_142)->shots_0 = shots_32;
    (&kernelContext_142)->lp_0 = lp_32;
    (&kernelContext_142)->ext_0 = ext_33;
    (&kernelContext_142)->engine_contacts_0 = engine_contacts_32;
    (&kernelContext_142)->crush_0 = crush_32;
    (&kernelContext_142)->crush_rw_0 = crush_rw_32;
    (&kernelContext_142)->crush_tab_0 = crush_tab_32;
    threadgroup array<uint, int(1024)> g_scan_32;
    (&kernelContext_142)->g_scan_0 = &g_scan_32;
    threadgroup array<float, int(64)> g_il_best_32;
    (&kernelContext_142)->g_il_best_0 = &g_il_best_32;
    threadgroup array<float, int(256)> g_gi_x_32;
    (&kernelContext_142)->g_gi_x_0 = &g_gi_x_32;
    threadgroup array<float, int(256)> g_gi_m_32;
    (&kernelContext_142)->g_gi_m_0 = &g_gi_m_32;
    threadgroup array<uint, int(1280)> g_gi_lo_32;
    (&kernelContext_142)->g_gi_lo_0 = &g_gi_lo_32;
    threadgroup array<uint, int(1280)> g_gi_hi_32;
    (&kernelContext_142)->g_gi_hi_0 = &g_gi_hi_32;
    uint _S1001 = a_counters_1(&kernelContext_142);
    uint _S1002 = _S1001 + 23U;
    uint _S1003 = atomic_load_explicit((&kernelContext_142)->atom_0+_S1002, memory_order_relaxed);
    bool hit_0 = _S1003 != 0U;
    atomic_store_explicit((&kernelContext_142)->atom_0+_S1002, 0U, memory_order_relaxed);
    uint il_x_0;
    if(hit_0)
    {
        uint _S1004 = groups_of_0((&kernelContext_142)->params_0->chunk_used_0, 64U);
        il_x_0 = _S1004;
    }
    else
    {
        il_x_0 = 0U;
    }
    set_args_0(25U, il_x_0, &kernelContext_142);
    if(hit_0)
    {
        uint _S1005 = groups_of_0((&kernelContext_142)->params_0->bond_used_0, 64U);
        il_x_0 = _S1005;
    }
    else
    {
        il_x_0 = 0U;
    }
    set_args_0(26U, il_x_0, &kernelContext_142);
    if(hit_0)
    {
        uint _S1006 = groups_of_0((&kernelContext_142)->params_0->body_count_0, 64U);
        il_x_0 = _S1006;
    }
    else
    {
        il_x_0 = 0U;
    }
    set_args_0(27U, il_x_0, &kernelContext_142);
    if(hit_0)
    {
        uint _S1007 = groups_of_0((&kernelContext_142)->params_0->shot_count_0, 64U);
        il_x_0 = _S1007;
    }
    else
    {
        il_x_0 = 0U;
    }
    set_args_0(28U, il_x_0, &kernelContext_142);
    int _S1008;
    if(hit_0)
    {
        _S1008 = int(1);
    }
    else
    {
        _S1008 = int(0);
    }
    set_args_0(29U, uint(_S1008), &kernelContext_142);
    uint b_42 = (&kernelContext_142)->params_0->body_count_0;
    bool _S1009;
    if(hit_0)
    {
        _S1009 = b_42 > 0U;
    }
    else
    {
        _S1009 = false;
    }
    if(_S1009)
    {
        il_x_0 = min(b_42, 65535U);
    }
    else
    {
        il_x_0 = 0U;
    }
    if(hit_0)
    {
        _S1009 = b_42 > 0U;
    }
    else
    {
        _S1009 = false;
    }
    uint il_y_0;
    if(_S1009)
    {
        il_y_0 = (b_42 + 65535U - 1U) / 65535U;
    }
    else
    {
        il_y_0 = 1U;
    }
    *((&kernelContext_142)->args_0+90U) = il_x_0;
    *((&kernelContext_142)->args_0+91U) = il_y_0;
    *((&kernelContext_142)->args_0+92U) = 1U;
    uint _S1010 = min((&kernelContext_142)->params_0->shot_count_0, 1024U);
    if(hit_0)
    {
        il_x_0 = _S1010;
    }
    else
    {
        il_x_0 = 0U;
    }
    set_args_0(31U, il_x_0, &kernelContext_142);
    return;
}

bool shot_is_box_0(uint k_31, KernelContext_0 thread* kernelContext_143)
{
    return ((float4(*(kernelContext_143->shots_0+(5U * k_31 + 2U))) ).w) == 2.0f;
}

float box_extent_0(const Quat_0 thread* q_25, float3 half_2, float3 axis_0)
{
    float _S1011 = half_2.x;
    float3 _S1012 = rotate_1(q_25, float3(1.0f, 0.0f, 0.0f));
    float _S1013 = _S1011 * abs(dot(_S1012, axis_0));
    float _S1014 = half_2.y;
    float3 _S1015 = rotate_1(q_25, float3(0.0f, 1.0f, 0.0f));
    float _S1016 = _S1013 + _S1014 * abs(dot(_S1015, axis_0));
    float _S1017 = half_2.z;
    float3 _S1018 = rotate_1(q_25, float3(0.0f, 0.0f, 1.0f));
    return _S1016 + _S1017 * abs(dot(_S1018, axis_0));
}

void sweep_axis_0(float3 axis_1, float3 o_6, float3 rel_3, float ext_34, float thread* t_in_5, float thread* t_out_0)
{
    float inf_1 = float_bits_0(2139095040U);
    float p_16 = dot(o_6, axis_1);
    float dv_1 = dot(rel_3, axis_1);
    if((abs(dv_1)) < 9.999999960041972e-13f)
    {
        if((abs(p_16)) > ext_34)
        {
            *t_in_5 = inf_1;
        }
        return;
    }
    float ta_2 = (- ext_34 - p_16) / dv_1;
    float tb_2 = (ext_34 - p_16) / dv_1;
    *t_in_5 = max(*t_in_5, min(ta_2, tb_2));
    *t_out_0 = min(*t_out_0, max(ta_2, tb_2));
    return;
}

[[kernel]] void fr_strike_entry(uint3 id_30 [[thread_position_in_grid]], FractureParams_0 constant* params_33 [[buffer(0)]], atomic<uint> device* atom_33 [[buffer(5)]], uint device* work_33 [[buffer(4)]], uint device* sort_33 [[buffer(11)]], packed_float4 device* loads_33 [[buffer(12)]], packed_float4 device* frames_33 [[buffer(6)]], packed_float4 device* bodies_33 [[buffer(7)]], packed_float4 device* chunks_33 [[buffer(1)]], Record_natural_0 device* manifolds_33 [[buffer(10)]], packed_uint4 device* bonds_33 [[buffer(2)]], uint device* args_33 [[buffer(13)]], uint device* info_33 [[buffer(15)]], ScanParams_0 constant* scan_33 [[buffer(14)]], packed_float4 device* parts_33 [[buffer(3)]], packed_float4 device* colliders_33 [[buffer(8)]], packed_uint4 device* collider_info_33 [[buffer(9)]], packed_float4 device* view_chunks_33 [[buffer(17)]], ViewParams_0 constant* view_33 [[buffer(16)]], packed_float4 device* objects_33 [[buffer(18)]], uint device* shot_bodies_33 [[buffer(20)]], float device* lines_33 [[buffer(19)]], packed_float4 device* geometry_33 [[buffer(21)]], packed_float4 device* shots_33 [[buffer(22)]], packed_float4 device* lp_33 [[buffer(24)]], packed_float4 device* ext_35 [[buffer(23)]], packed_float4 device* engine_contacts_33 [[buffer(25)]], CrushParams_0 constant* crush_33 [[buffer(28)]], packed_float4 device* crush_rw_33 [[buffer(27)]], packed_float4 device* crush_tab_33 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_144;
    (&kernelContext_144)->params_0 = params_33;
    (&kernelContext_144)->atom_0 = atom_33;
    (&kernelContext_144)->work_0 = work_33;
    (&kernelContext_144)->sort_0 = sort_33;
    (&kernelContext_144)->loads_0 = loads_33;
    (&kernelContext_144)->frames_0 = frames_33;
    (&kernelContext_144)->bodies_0 = bodies_33;
    (&kernelContext_144)->chunks_0 = chunks_33;
    (&kernelContext_144)->manifolds_0 = manifolds_33;
    (&kernelContext_144)->bonds_0 = bonds_33;
    (&kernelContext_144)->args_0 = args_33;
    (&kernelContext_144)->info_0 = info_33;
    (&kernelContext_144)->scan_0 = scan_33;
    (&kernelContext_144)->parts_0 = parts_33;
    (&kernelContext_144)->colliders_0 = colliders_33;
    (&kernelContext_144)->collider_info_0 = collider_info_33;
    (&kernelContext_144)->view_chunks_0 = view_chunks_33;
    (&kernelContext_144)->view_0 = view_33;
    (&kernelContext_144)->objects_0 = objects_33;
    (&kernelContext_144)->shot_bodies_0 = shot_bodies_33;
    (&kernelContext_144)->lines_0 = lines_33;
    (&kernelContext_144)->geometry_0 = geometry_33;
    (&kernelContext_144)->shots_0 = shots_33;
    (&kernelContext_144)->lp_0 = lp_33;
    (&kernelContext_144)->ext_0 = ext_35;
    (&kernelContext_144)->engine_contacts_0 = engine_contacts_33;
    (&kernelContext_144)->crush_0 = crush_33;
    (&kernelContext_144)->crush_rw_0 = crush_rw_33;
    (&kernelContext_144)->crush_tab_0 = crush_tab_33;
    threadgroup array<uint, int(1024)> g_scan_33;
    (&kernelContext_144)->g_scan_0 = &g_scan_33;
    threadgroup array<float, int(64)> g_il_best_33;
    (&kernelContext_144)->g_il_best_0 = &g_il_best_33;
    threadgroup array<float, int(256)> g_gi_x_33;
    (&kernelContext_144)->g_gi_x_0 = &g_gi_x_33;
    threadgroup array<float, int(256)> g_gi_m_33;
    (&kernelContext_144)->g_gi_m_0 = &g_gi_m_33;
    threadgroup array<uint, int(1280)> g_gi_lo_33;
    (&kernelContext_144)->g_gi_lo_0 = &g_gi_lo_33;
    threadgroup array<uint, int(1280)> g_gi_hi_33;
    (&kernelContext_144)->g_gi_hi_0 = &g_gi_hi_33;
    uint k_32 = id_30.x;
    bool _S1019 = live_0(k_32, &kernelContext_144);
    bool _S1020;
    if(!_S1019)
    {
        _S1020 = true;
    }
    else
    {
        _S1020 = ((&kernelContext_144)->params_0->shot_count_0) == 0U;
    }
    if(_S1020)
    {
        return;
    }
    uint _S1021 = body_of_0(k_32, &kernelContext_144);
    thread uint shot_5;
    bool _S1022 = struck_0(_S1021, &shot_5, &kernelContext_144);
    if(!_S1022)
    {
        return;
    }
    uint _S1023 = strike_at_0(_S1021, &kernelContext_144);
    float4 _S1024 = float4(*((&kernelContext_144)->frames_0+(_S1023 + 1U))) ;
    float3 from_0 = (float4(*((&kernelContext_144)->frames_0+_S1023)) ).xyz;
    float3 rel_4 = _S1024.xyz;
    float3 d_21 = rel_4 / float3(max(length(rel_4), 9.999999960041972e-13f)) ;
    float _S1025 = (float4(*((&kernelContext_144)->shots_0+5U * shot_5)) ).y;
    thread Quat_0 q_26;
    float3 _S1026 = chunk_box_world_0(k_32, &q_26, &kernelContext_144);
    uint _S1027 = 3U * k_32;
    Quat_0 _S1028 = quat_of_0(float4(*((&kernelContext_144)->geometry_0+(_S1027 + 2U))) );
    thread Quat_0 _S1029 = q_26;
    thread Quat_0 _S1030 = _S1028;
    Quat_0 _S1031 = quat_mul_0(&_S1029, &_S1030);
    thread Quat_0 _S1032 = _S1031;
    Quat_0 _S1033 = normalized_0(&_S1032);
    float3 _S1034 = (float4(*((&kernelContext_144)->geometry_0+(_S1027 + 1U))) ).xyz;
    float _S1035 = float_bits_0(2139095040U);
    thread float t_in_6 = 0.0f;
    thread float t_out_1 = (&kernelContext_144)->params_0->dt_0;
    bool _S1036 = shot_is_box_0(shot_5, &kernelContext_144);
    uint i_16;
    if(_S1036)
    {
        thread float3 c_21;
        thread float3 vs_2;
        thread Quat_0 qs_2;
        shot_motion_0(shot_5, &c_21, &vs_2, &qs_2, &kernelContext_144);
        float3 _S1037 = (float4(*((&kernelContext_144)->shots_0+(5U * shot_5 + 4U))) ).xyz;
        float3 _S1038 = from_0 - _S1026;
        i_16 = 0U;
        for(;;)
        {
            if(i_16 < 3U)
            {
            }
            else
            {
                break;
            }
            float3 _S1039 = float3(0.0f) ;
            thread float3 e_3 = _S1039;
            e_3[i_16] = 1.0f;
            thread Quat_0 _S1040 = _S1033;
            float3 _S1041 = rotate_0(&_S1040, e_3);
            thread Quat_0 _S1042 = qs_2;
            float3 _S1043 = rotate_0(&_S1042, e_3);
            thread Quat_0 _S1044 = qs_2;
            float _S1045 = box_extent_0(&_S1044, _S1037, _S1041);
            sweep_axis_0(_S1041, _S1038, rel_4, _S1034[i_16] + _S1045, &t_in_6, &t_out_1);
            thread Quat_0 _S1046 = _S1033;
            float _S1047 = box_extent_0(&_S1046, _S1034, _S1043);
            sweep_axis_0(_S1043, _S1038, rel_4, _S1047 + _S1037[i_16], &t_in_6, &t_out_1);
            uint j_7 = 0U;
            for(;;)
            {
                if(j_7 < 3U)
                {
                }
                else
                {
                    break;
                }
                thread float3 f_10 = _S1039;
                f_10[j_7] = 1.0f;
                thread Quat_0 _S1048 = qs_2;
                float3 _S1049 = rotate_0(&_S1048, f_10);
                float3 n_4 = cross(_S1041, _S1049);
                float len_0 = length(n_4);
                if(len_0 < 9.99999997475242708e-07f)
                {
                    j_7 = j_7 + 1U;
                    continue;
                }
                float3 n_5 = n_4 / float3(len_0) ;
                thread Quat_0 _S1050 = _S1033;
                float _S1051 = box_extent_0(&_S1050, _S1034, n_5);
                thread Quat_0 _S1052 = qs_2;
                float _S1053 = box_extent_0(&_S1052, _S1037, n_5);
                sweep_axis_0(n_5, _S1038, rel_4, _S1051 + _S1053, &t_in_6, &t_out_1);
                j_7 = j_7 + 1U;
            }
            i_16 = i_16 + 1U;
        }
    }
    else
    {
        i_16 = 0U;
        for(;;)
        {
            if(i_16 < 3U)
            {
            }
            else
            {
                break;
            }
            thread float3 e_4 = float3(0.0f) ;
            e_4[i_16] = 1.0f;
            thread Quat_0 _S1054 = _S1033;
            float3 _S1055 = rotate_0(&_S1054, e_4);
            float o_7 = dot(from_0 - _S1026, _S1055);
            float dv_2 = dot(rel_4, _S1055);
            float ext_36 = _S1034[i_16] + _S1025;
            if((abs(dv_2)) < 9.999999960041972e-13f)
            {
                if((abs(o_7)) > ext_36)
                {
                    t_in_6 = _S1035;
                }
                i_16 = i_16 + 1U;
                continue;
            }
            float ta_3 = (- ext_36 - o_7) / dv_2;
            float tb_3 = (ext_36 - o_7) / dv_2;
            t_in_6 = max(t_in_6, min(ta_3, tb_3));
            t_out_1 = min(t_out_1, max(ta_3, tb_3));
            i_16 = i_16 + 1U;
        }
    }
    uint _S1056 = a_strike_0(&kernelContext_144);
    uint at_15 = _S1056 + 9U * _S1021;
    if(t_in_6 <= t_out_1)
    {
        uint _S1057 = atomic_fetch_min_explicit((&kernelContext_144)->atom_0+(at_15 + 6U), (as_type<uint>((t_in_6))), memory_order_relaxed);
    }
    float3 r_24 = _S1026 - (from_0 + rel_4 * float3(_S1024.w) );
    float along_1 = dot(r_24, d_21);
    float dist_0 = length(r_24 - d_21 * float3(along_1) ) + abs(along_1) * 0.00100000004749745f;
    uint _S1058 = a_strike_dist_0(&kernelContext_144);
    uint _S1059 = (as_type<uint>((dist_0)));
    atomic_store_explicit((&kernelContext_144)->atom_0+(_S1058 + k_32), _S1059, memory_order_relaxed);
    uint _S1060 = atomic_fetch_min_explicit((&kernelContext_144)->atom_0+(at_15 + 7U), _S1059, memory_order_relaxed);
    return;
}

[[kernel]] void fr_strike_nearest(uint3 id_31 [[thread_position_in_grid]], FractureParams_0 constant* params_34 [[buffer(0)]], atomic<uint> device* atom_34 [[buffer(5)]], uint device* work_34 [[buffer(4)]], uint device* sort_34 [[buffer(11)]], packed_float4 device* loads_34 [[buffer(12)]], packed_float4 device* frames_34 [[buffer(6)]], packed_float4 device* bodies_34 [[buffer(7)]], packed_float4 device* chunks_34 [[buffer(1)]], Record_natural_0 device* manifolds_34 [[buffer(10)]], packed_uint4 device* bonds_34 [[buffer(2)]], uint device* args_34 [[buffer(13)]], uint device* info_34 [[buffer(15)]], ScanParams_0 constant* scan_34 [[buffer(14)]], packed_float4 device* parts_34 [[buffer(3)]], packed_float4 device* colliders_34 [[buffer(8)]], packed_uint4 device* collider_info_34 [[buffer(9)]], packed_float4 device* view_chunks_34 [[buffer(17)]], ViewParams_0 constant* view_34 [[buffer(16)]], packed_float4 device* objects_34 [[buffer(18)]], uint device* shot_bodies_34 [[buffer(20)]], float device* lines_34 [[buffer(19)]], packed_float4 device* geometry_34 [[buffer(21)]], packed_float4 device* shots_34 [[buffer(22)]], packed_float4 device* lp_34 [[buffer(24)]], packed_float4 device* ext_37 [[buffer(23)]], packed_float4 device* engine_contacts_34 [[buffer(25)]], CrushParams_0 constant* crush_34 [[buffer(28)]], packed_float4 device* crush_rw_34 [[buffer(27)]], packed_float4 device* crush_tab_34 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_145;
    (&kernelContext_145)->params_0 = params_34;
    (&kernelContext_145)->atom_0 = atom_34;
    (&kernelContext_145)->work_0 = work_34;
    (&kernelContext_145)->sort_0 = sort_34;
    (&kernelContext_145)->loads_0 = loads_34;
    (&kernelContext_145)->frames_0 = frames_34;
    (&kernelContext_145)->bodies_0 = bodies_34;
    (&kernelContext_145)->chunks_0 = chunks_34;
    (&kernelContext_145)->manifolds_0 = manifolds_34;
    (&kernelContext_145)->bonds_0 = bonds_34;
    (&kernelContext_145)->args_0 = args_34;
    (&kernelContext_145)->info_0 = info_34;
    (&kernelContext_145)->scan_0 = scan_34;
    (&kernelContext_145)->parts_0 = parts_34;
    (&kernelContext_145)->colliders_0 = colliders_34;
    (&kernelContext_145)->collider_info_0 = collider_info_34;
    (&kernelContext_145)->view_chunks_0 = view_chunks_34;
    (&kernelContext_145)->view_0 = view_34;
    (&kernelContext_145)->objects_0 = objects_34;
    (&kernelContext_145)->shot_bodies_0 = shot_bodies_34;
    (&kernelContext_145)->lines_0 = lines_34;
    (&kernelContext_145)->geometry_0 = geometry_34;
    (&kernelContext_145)->shots_0 = shots_34;
    (&kernelContext_145)->lp_0 = lp_34;
    (&kernelContext_145)->ext_0 = ext_37;
    (&kernelContext_145)->engine_contacts_0 = engine_contacts_34;
    (&kernelContext_145)->crush_0 = crush_34;
    (&kernelContext_145)->crush_rw_0 = crush_rw_34;
    (&kernelContext_145)->crush_tab_0 = crush_tab_34;
    threadgroup array<uint, int(1024)> g_scan_34;
    (&kernelContext_145)->g_scan_0 = &g_scan_34;
    threadgroup array<float, int(64)> g_il_best_34;
    (&kernelContext_145)->g_il_best_0 = &g_il_best_34;
    threadgroup array<float, int(256)> g_gi_x_34;
    (&kernelContext_145)->g_gi_x_0 = &g_gi_x_34;
    threadgroup array<float, int(256)> g_gi_m_34;
    (&kernelContext_145)->g_gi_m_0 = &g_gi_m_34;
    threadgroup array<uint, int(1280)> g_gi_lo_34;
    (&kernelContext_145)->g_gi_lo_0 = &g_gi_lo_34;
    threadgroup array<uint, int(1280)> g_gi_hi_34;
    (&kernelContext_145)->g_gi_hi_0 = &g_gi_hi_34;
    uint k_33 = id_31.x;
    bool _S1061 = live_0(k_33, &kernelContext_145);
    bool _S1062;
    if(!_S1061)
    {
        _S1062 = true;
    }
    else
    {
        _S1062 = ((&kernelContext_145)->params_0->shot_count_0) == 0U;
    }
    if(_S1062)
    {
        return;
    }
    uint _S1063 = body_of_0(k_33, &kernelContext_145);
    thread uint shot_6;
    bool _S1064 = struck_0(_S1063, &shot_6, &kernelContext_145);
    if(!_S1064)
    {
        return;
    }
    uint _S1065 = a_strike_0(&kernelContext_145);
    uint at_16 = _S1065 + 9U * _S1063;
    uint _S1066 = a_strike_dist_0(&kernelContext_145);
    uint _S1067 = atomic_load_explicit((&kernelContext_145)->atom_0+(_S1066 + k_33), memory_order_relaxed);
    uint _S1068 = atomic_load_explicit((&kernelContext_145)->atom_0+(at_16 + 7U), memory_order_relaxed);
    if(_S1067 == _S1068)
    {
        uint _S1069 = atomic_fetch_min_explicit((&kernelContext_145)->atom_0+(at_16 + 8U), k_33, memory_order_relaxed);
    }
    return;
}

float shot_lead_0(uint k_34, float3 d_22, KernelContext_0 thread* kernelContext_146)
{
    bool _S1070 = shot_is_box_0(k_34, kernelContext_146);
    if(!_S1070)
    {
        return (float4(*(kernelContext_146->shots_0+5U * k_34)) ).y;
    }
    thread float3 c_22;
    thread float3 vs_3;
    thread Quat_0 qs_3;
    shot_motion_0(k_34, &c_22, &vs_3, &qs_3, kernelContext_146);
    float3 _S1071 = (float4(*(kernelContext_146->shots_0+(5U * k_34 + 4U))) ).xyz;
    thread Quat_0 _S1072 = qs_3;
    float _S1073 = box_extent_0(&_S1072, _S1071, d_22);
    return _S1073;
}

[[kernel]] void fr_strike_force(uint3 id_32 [[thread_position_in_grid]], FractureParams_0 constant* params_35 [[buffer(0)]], atomic<uint> device* atom_35 [[buffer(5)]], uint device* work_35 [[buffer(4)]], uint device* sort_35 [[buffer(11)]], packed_float4 device* loads_35 [[buffer(12)]], packed_float4 device* frames_35 [[buffer(6)]], packed_float4 device* bodies_35 [[buffer(7)]], packed_float4 device* chunks_35 [[buffer(1)]], Record_natural_0 device* manifolds_35 [[buffer(10)]], packed_uint4 device* bonds_35 [[buffer(2)]], uint device* args_35 [[buffer(13)]], uint device* info_35 [[buffer(15)]], ScanParams_0 constant* scan_35 [[buffer(14)]], packed_float4 device* parts_35 [[buffer(3)]], packed_float4 device* colliders_35 [[buffer(8)]], packed_uint4 device* collider_info_35 [[buffer(9)]], packed_float4 device* view_chunks_35 [[buffer(17)]], ViewParams_0 constant* view_35 [[buffer(16)]], packed_float4 device* objects_35 [[buffer(18)]], uint device* shot_bodies_35 [[buffer(20)]], float device* lines_35 [[buffer(19)]], packed_float4 device* geometry_35 [[buffer(21)]], packed_float4 device* shots_35 [[buffer(22)]], packed_float4 device* lp_35 [[buffer(24)]], packed_float4 device* ext_38 [[buffer(23)]], packed_float4 device* engine_contacts_35 [[buffer(25)]], CrushParams_0 constant* crush_35 [[buffer(28)]], packed_float4 device* crush_rw_35 [[buffer(27)]], packed_float4 device* crush_tab_35 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_147;
    (&kernelContext_147)->params_0 = params_35;
    (&kernelContext_147)->atom_0 = atom_35;
    (&kernelContext_147)->work_0 = work_35;
    (&kernelContext_147)->sort_0 = sort_35;
    (&kernelContext_147)->loads_0 = loads_35;
    (&kernelContext_147)->frames_0 = frames_35;
    (&kernelContext_147)->bodies_0 = bodies_35;
    (&kernelContext_147)->chunks_0 = chunks_35;
    (&kernelContext_147)->manifolds_0 = manifolds_35;
    (&kernelContext_147)->bonds_0 = bonds_35;
    (&kernelContext_147)->args_0 = args_35;
    (&kernelContext_147)->info_0 = info_35;
    (&kernelContext_147)->scan_0 = scan_35;
    (&kernelContext_147)->parts_0 = parts_35;
    (&kernelContext_147)->colliders_0 = colliders_35;
    (&kernelContext_147)->collider_info_0 = collider_info_35;
    (&kernelContext_147)->view_chunks_0 = view_chunks_35;
    (&kernelContext_147)->view_0 = view_35;
    (&kernelContext_147)->objects_0 = objects_35;
    (&kernelContext_147)->shot_bodies_0 = shot_bodies_35;
    (&kernelContext_147)->lines_0 = lines_35;
    (&kernelContext_147)->geometry_0 = geometry_35;
    (&kernelContext_147)->shots_0 = shots_35;
    (&kernelContext_147)->lp_0 = lp_35;
    (&kernelContext_147)->ext_0 = ext_38;
    (&kernelContext_147)->engine_contacts_0 = engine_contacts_35;
    (&kernelContext_147)->crush_0 = crush_35;
    (&kernelContext_147)->crush_rw_0 = crush_rw_35;
    (&kernelContext_147)->crush_tab_0 = crush_tab_35;
    threadgroup array<uint, int(1024)> g_scan_35;
    (&kernelContext_147)->g_scan_0 = &g_scan_35;
    threadgroup array<float, int(64)> g_il_best_35;
    (&kernelContext_147)->g_il_best_0 = &g_il_best_35;
    threadgroup array<float, int(256)> g_gi_x_35;
    (&kernelContext_147)->g_gi_x_0 = &g_gi_x_35;
    threadgroup array<float, int(256)> g_gi_m_35;
    (&kernelContext_147)->g_gi_m_0 = &g_gi_m_35;
    threadgroup array<uint, int(1280)> g_gi_lo_35;
    (&kernelContext_147)->g_gi_lo_0 = &g_gi_lo_35;
    threadgroup array<uint, int(1280)> g_gi_hi_35;
    (&kernelContext_147)->g_gi_hi_0 = &g_gi_hi_35;
    uint b_43 = id_32.x;
    bool _S1074;
    if(b_43 >= (params_35->body_count_0))
    {
        _S1074 = true;
    }
    else
    {
        _S1074 = ((&kernelContext_147)->params_0->shot_count_0) == 0U;
    }
    if(_S1074)
    {
        return;
    }
    thread uint shot_7;
    bool _S1075 = struck_0(b_43, &shot_7, &kernelContext_147);
    if(!_S1075)
    {
        return;
    }
    uint _S1076 = a_strike_0(&kernelContext_147);
    uint at_17 = _S1076 + 9U * b_43;
    uint _S1077 = atomic_load_explicit((&kernelContext_147)->atom_0+(at_17 + 6U), memory_order_relaxed);
    float t_in_7 = (as_type<float>((_S1077)));
    uint entry_3 = atomic_load_explicit((&kernelContext_147)->atom_0+(at_17 + 8U), memory_order_relaxed);
    uint _S1078 = strike_at_0(b_43, &kernelContext_147);
    if(!(t_in_7 <= ((&kernelContext_147)->params_0->dt_0)))
    {
        _S1074 = true;
    }
    else
    {
        _S1074 = entry_3 == 4294967295U;
    }
    if(_S1074)
    {
        (*((&kernelContext_147)->frames_0+_S1078))[int(3)] = 0.0f;
        return;
    }
    float4 _S1079 = float4(*((&kernelContext_147)->frames_0+_S1078)) ;
    float3 rel_5 = (float4(*((&kernelContext_147)->frames_0+(_S1078 + 1U))) ).xyz;
    float speed_14 = length(rel_5);
    float3 d_23 = rel_5 / float3(max(speed_14, 9.999999960041972e-13f)) ;
    float4 _S1080 = float4(*((&kernelContext_147)->shots_0+5U * shot_7)) ;
    float _S1081 = shot_lead_0(shot_7, d_23, &kernelContext_147);
    float _S1082 = max(_S1080.z, 0.00100000004749745f);
    float m_imp_0 = _S1080.w;
    float e_imp_0 = (float4(*((&kernelContext_147)->shots_0+(5U * shot_7 + 1U))) ).x;
    float3 contact_17 = _S1079.xyz + rel_5 * float3(t_in_7)  + d_23 * float3(_S1081) ;
    float inv_mass_5 = (float4(*((&kernelContext_147)->bodies_0+7U * b_43)) ).w;
    bool anchored_1 = inv_mass_5 == 0.0f;
    float m_body_1;
    if(anchored_1)
    {
        m_body_1 = 0.0f;
    }
    else
    {
        m_body_1 = 1.0f / inv_mass_5;
    }
    float m_eff_6;
    if(anchored_1)
    {
        m_eff_6 = m_imp_0;
    }
    else
    {
        m_eff_6 = m_imp_0 * m_body_1 / (m_imp_0 + m_body_1);
    }
    float modulus_1 = 1.0f / (1.0f / e_imp_0 + 1.0f / (float4(*((&kernelContext_147)->geometry_0+(3U * entry_3 + 1U))) ).w);
    *((&kernelContext_147)->frames_0+(_S1078 + 2U)) = packed_float4(float4(contact_17, m_eff_6 * speed_14 / (2.86999988555908203f * pow(m_eff_6 * m_eff_6 / (_S1082 * modulus_1 * modulus_1 * max(speed_14, 0.00100000004749745f)), 0.20000000298023224f)))) ;
    return;
}

bool strike_share_breaks_0(uint4 bond_1, float3 contact_18, float force_2, KernelContext_0 thread* kernelContext_148)
{
    thread Quat_0 q_27;
    float3 _S1083 = chunk_box_world_0(bond_1.x, &q_27, kernelContext_148);
    float3 _S1084 = chunk_box_world_0(bond_1.y, &q_27, kernelContext_148);
    float dist_1 = length(float3(0.5f)  * (_S1083 + _S1084) - contact_18);
    return (force_2 * min(1.0f, (as_type<float>((bond_1.w))) / (6.28318548202514648f * max(dist_1 * dist_1, 9.999999960041972e-13f)))) > (as_type<float>((bond_1.z)));
}

[[kernel]] void fr_strike_breaks(uint3 id_33 [[thread_position_in_grid]], FractureParams_0 constant* params_36 [[buffer(0)]], atomic<uint> device* atom_36 [[buffer(5)]], uint device* work_36 [[buffer(4)]], uint device* sort_36 [[buffer(11)]], packed_float4 device* loads_36 [[buffer(12)]], packed_float4 device* frames_36 [[buffer(6)]], packed_float4 device* bodies_36 [[buffer(7)]], packed_float4 device* chunks_36 [[buffer(1)]], Record_natural_0 device* manifolds_36 [[buffer(10)]], packed_uint4 device* bonds_36 [[buffer(2)]], uint device* args_36 [[buffer(13)]], uint device* info_36 [[buffer(15)]], ScanParams_0 constant* scan_36 [[buffer(14)]], packed_float4 device* parts_36 [[buffer(3)]], packed_float4 device* colliders_36 [[buffer(8)]], packed_uint4 device* collider_info_36 [[buffer(9)]], packed_float4 device* view_chunks_36 [[buffer(17)]], ViewParams_0 constant* view_36 [[buffer(16)]], packed_float4 device* objects_36 [[buffer(18)]], uint device* shot_bodies_36 [[buffer(20)]], float device* lines_36 [[buffer(19)]], packed_float4 device* geometry_36 [[buffer(21)]], packed_float4 device* shots_36 [[buffer(22)]], packed_float4 device* lp_36 [[buffer(24)]], packed_float4 device* ext_39 [[buffer(23)]], packed_float4 device* engine_contacts_36 [[buffer(25)]], CrushParams_0 constant* crush_36 [[buffer(28)]], packed_float4 device* crush_rw_36 [[buffer(27)]], packed_float4 device* crush_tab_36 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_149;
    (&kernelContext_149)->params_0 = params_36;
    (&kernelContext_149)->atom_0 = atom_36;
    (&kernelContext_149)->work_0 = work_36;
    (&kernelContext_149)->sort_0 = sort_36;
    (&kernelContext_149)->loads_0 = loads_36;
    (&kernelContext_149)->frames_0 = frames_36;
    (&kernelContext_149)->bodies_0 = bodies_36;
    (&kernelContext_149)->chunks_0 = chunks_36;
    (&kernelContext_149)->manifolds_0 = manifolds_36;
    (&kernelContext_149)->bonds_0 = bonds_36;
    (&kernelContext_149)->args_0 = args_36;
    (&kernelContext_149)->info_0 = info_36;
    (&kernelContext_149)->scan_0 = scan_36;
    (&kernelContext_149)->parts_0 = parts_36;
    (&kernelContext_149)->colliders_0 = colliders_36;
    (&kernelContext_149)->collider_info_0 = collider_info_36;
    (&kernelContext_149)->view_chunks_0 = view_chunks_36;
    (&kernelContext_149)->view_0 = view_36;
    (&kernelContext_149)->objects_0 = objects_36;
    (&kernelContext_149)->shot_bodies_0 = shot_bodies_36;
    (&kernelContext_149)->lines_0 = lines_36;
    (&kernelContext_149)->geometry_0 = geometry_36;
    (&kernelContext_149)->shots_0 = shots_36;
    (&kernelContext_149)->lp_0 = lp_36;
    (&kernelContext_149)->ext_0 = ext_39;
    (&kernelContext_149)->engine_contacts_0 = engine_contacts_36;
    (&kernelContext_149)->crush_0 = crush_36;
    (&kernelContext_149)->crush_rw_0 = crush_rw_36;
    (&kernelContext_149)->crush_tab_0 = crush_tab_36;
    threadgroup array<uint, int(1024)> g_scan_36;
    (&kernelContext_149)->g_scan_0 = &g_scan_36;
    threadgroup array<float, int(64)> g_il_best_36;
    (&kernelContext_149)->g_il_best_0 = &g_il_best_36;
    threadgroup array<float, int(256)> g_gi_x_36;
    (&kernelContext_149)->g_gi_x_0 = &g_gi_x_36;
    threadgroup array<float, int(256)> g_gi_m_36;
    (&kernelContext_149)->g_gi_m_0 = &g_gi_m_36;
    threadgroup array<uint, int(1280)> g_gi_lo_36;
    (&kernelContext_149)->g_gi_lo_0 = &g_gi_lo_36;
    threadgroup array<uint, int(1280)> g_gi_hi_36;
    (&kernelContext_149)->g_gi_hi_0 = &g_gi_hi_36;
    uint i_17 = id_33.x;
    bool _S1085;
    if(i_17 >= (params_36->bond_used_0))
    {
        _S1085 = true;
    }
    else
    {
        _S1085 = ((&kernelContext_149)->params_0->shot_count_0) == 0U;
    }
    if(_S1085)
    {
        _S1085 = true;
    }
    else
    {
        uint _S1086 = w_alive_0(&kernelContext_149);
        _S1085 = (*((&kernelContext_149)->work_0+(_S1086 + i_17))) == 0U;
    }
    if(_S1085)
    {
        return;
    }
    uint4 _S1087 = uint4(*((&kernelContext_149)->bonds_0+i_17)) ;
    uint _S1088 = body_of_0(_S1087.x, &kernelContext_149);
    thread uint shot_8;
    bool _S1089 = struck_0(_S1088, &shot_8, &kernelContext_149);
    if(!_S1089)
    {
        return;
    }
    uint _S1090 = strike_at_0(_S1088, &kernelContext_149);
    float4 _S1091 = float4(*((&kernelContext_149)->frames_0+(_S1090 + 2U))) ;
    bool _S1092 = strike_share_breaks_0(_S1087, _S1091.xyz, _S1091.w, &kernelContext_149);
    if(_S1092)
    {
        uint _S1093 = w_alive_0(&kernelContext_149);
        *((&kernelContext_149)->work_0+(_S1093 + i_17)) = 0U;
        uint _S1094 = a_dirty_0(&kernelContext_149);
        uint _S1095 = atomic_fetch_or_explicit((&kernelContext_149)->atom_0+(_S1094 + _S1088), 1U, memory_order_relaxed);
        uint _S1096 = a_counters_1(&kernelContext_149);
        uint _S1097 = atomic_fetch_add_explicit((&kernelContext_149)->atom_0+_S1096, 1U, memory_order_relaxed);
        uint _S1098 = atomic_fetch_add_explicit((&kernelContext_149)->atom_0+(_S1096 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_17, &kernelContext_149);
    }
    return;
}

[[kernel]] void fr_strike_radial(uint3 id_34 [[thread_position_in_grid]], FractureParams_0 constant* params_37 [[buffer(0)]], atomic<uint> device* atom_37 [[buffer(5)]], uint device* work_37 [[buffer(4)]], uint device* sort_37 [[buffer(11)]], packed_float4 device* loads_37 [[buffer(12)]], packed_float4 device* frames_37 [[buffer(6)]], packed_float4 device* bodies_37 [[buffer(7)]], packed_float4 device* chunks_37 [[buffer(1)]], Record_natural_0 device* manifolds_37 [[buffer(10)]], packed_uint4 device* bonds_37 [[buffer(2)]], uint device* args_37 [[buffer(13)]], uint device* info_37 [[buffer(15)]], ScanParams_0 constant* scan_37 [[buffer(14)]], packed_float4 device* parts_37 [[buffer(3)]], packed_float4 device* colliders_37 [[buffer(8)]], packed_uint4 device* collider_info_37 [[buffer(9)]], packed_float4 device* view_chunks_37 [[buffer(17)]], ViewParams_0 constant* view_37 [[buffer(16)]], packed_float4 device* objects_37 [[buffer(18)]], uint device* shot_bodies_37 [[buffer(20)]], float device* lines_37 [[buffer(19)]], packed_float4 device* geometry_37 [[buffer(21)]], packed_float4 device* shots_37 [[buffer(22)]], packed_float4 device* lp_37 [[buffer(24)]], packed_float4 device* ext_40 [[buffer(23)]], packed_float4 device* engine_contacts_37 [[buffer(25)]], CrushParams_0 constant* crush_37 [[buffer(28)]], packed_float4 device* crush_rw_37 [[buffer(27)]], packed_float4 device* crush_tab_37 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_150;
    (&kernelContext_150)->params_0 = params_37;
    (&kernelContext_150)->atom_0 = atom_37;
    (&kernelContext_150)->work_0 = work_37;
    (&kernelContext_150)->sort_0 = sort_37;
    (&kernelContext_150)->loads_0 = loads_37;
    (&kernelContext_150)->frames_0 = frames_37;
    (&kernelContext_150)->bodies_0 = bodies_37;
    (&kernelContext_150)->chunks_0 = chunks_37;
    (&kernelContext_150)->manifolds_0 = manifolds_37;
    (&kernelContext_150)->bonds_0 = bonds_37;
    (&kernelContext_150)->args_0 = args_37;
    (&kernelContext_150)->info_0 = info_37;
    (&kernelContext_150)->scan_0 = scan_37;
    (&kernelContext_150)->parts_0 = parts_37;
    (&kernelContext_150)->colliders_0 = colliders_37;
    (&kernelContext_150)->collider_info_0 = collider_info_37;
    (&kernelContext_150)->view_chunks_0 = view_chunks_37;
    (&kernelContext_150)->view_0 = view_37;
    (&kernelContext_150)->objects_0 = objects_37;
    (&kernelContext_150)->shot_bodies_0 = shot_bodies_37;
    (&kernelContext_150)->lines_0 = lines_37;
    (&kernelContext_150)->geometry_0 = geometry_37;
    (&kernelContext_150)->shots_0 = shots_37;
    (&kernelContext_150)->lp_0 = lp_37;
    (&kernelContext_150)->ext_0 = ext_40;
    (&kernelContext_150)->engine_contacts_0 = engine_contacts_37;
    (&kernelContext_150)->crush_0 = crush_37;
    (&kernelContext_150)->crush_rw_0 = crush_rw_37;
    (&kernelContext_150)->crush_tab_0 = crush_tab_37;
    threadgroup array<uint, int(1024)> g_scan_37;
    (&kernelContext_150)->g_scan_0 = &g_scan_37;
    threadgroup array<float, int(64)> g_il_best_37;
    (&kernelContext_150)->g_il_best_0 = &g_il_best_37;
    threadgroup array<float, int(256)> g_gi_x_37;
    (&kernelContext_150)->g_gi_x_0 = &g_gi_x_37;
    threadgroup array<float, int(256)> g_gi_m_37;
    (&kernelContext_150)->g_gi_m_0 = &g_gi_m_37;
    threadgroup array<uint, int(1280)> g_gi_lo_37;
    (&kernelContext_150)->g_gi_lo_0 = &g_gi_lo_37;
    threadgroup array<uint, int(1280)> g_gi_hi_37;
    (&kernelContext_150)->g_gi_hi_0 = &g_gi_hi_37;
    uint i_18 = id_34.x;
    bool _S1099;
    if(i_18 >= (params_37->bond_used_0))
    {
        _S1099 = true;
    }
    else
    {
        _S1099 = ((&kernelContext_150)->params_0->shot_count_0) == 0U;
    }
    if(_S1099)
    {
        _S1099 = true;
    }
    else
    {
        uint _S1100 = w_alive_0(&kernelContext_150);
        _S1099 = (*((&kernelContext_150)->work_0+(_S1100 + i_18))) == 0U;
    }
    if(_S1099)
    {
        return;
    }
    uint4 _S1101 = uint4(*((&kernelContext_150)->bonds_0+i_18)) ;
    uint _S1102 = _S1101.x;
    uint _S1103 = body_of_0(_S1102, &kernelContext_150);
    thread uint shot_9;
    bool _S1104 = struck_0(_S1103, &shot_9, &kernelContext_150);
    if(!_S1104)
    {
        return;
    }
    uint _S1105 = strike_at_0(_S1103, &kernelContext_150);
    float3 contact_19 = (float4(*((&kernelContext_150)->frames_0+(_S1105 + 2U))) ).xyz;
    thread Quat_0 q_28;
    float3 _S1106 = chunk_box_world_0(_S1102, &q_28, &kernelContext_150);
    float3 _S1107 = chunk_box_world_0(_S1101.y, &q_28, &kernelContext_150);
    if((length(float3(0.5f)  * (_S1106 + _S1107) - contact_19)) <= ((&kernelContext_150)->params_0->strike_radius_0))
    {
        uint _S1108 = w_alive_0(&kernelContext_150);
        *((&kernelContext_150)->work_0+(_S1108 + i_18)) = 0U;
        uint _S1109 = a_dirty_0(&kernelContext_150);
        uint _S1110 = atomic_fetch_or_explicit((&kernelContext_150)->atom_0+(_S1109 + _S1103), 1U, memory_order_relaxed);
        uint _S1111 = a_counters_1(&kernelContext_150);
        uint _S1112 = atomic_fetch_add_explicit((&kernelContext_150)->atom_0+_S1111, 1U, memory_order_relaxed);
        uint _S1113 = atomic_fetch_add_explicit((&kernelContext_150)->atom_0+(_S1111 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_18, &kernelContext_150);
    }
    return;
}

uint a_lp_0(uint b_44, KernelContext_0 thread* kernelContext_151)
{
    uint _S1114 = a_strike_0(kernelContext_151);
    return _S1114 + 9U * kernelContext_151->params_0->body_count_0 + 14U * b_44;
}

[[kernel]] void fr_lp_clear(uint3 id_35 [[thread_position_in_grid]], FractureParams_0 constant* params_38 [[buffer(0)]], atomic<uint> device* atom_38 [[buffer(5)]], uint device* work_38 [[buffer(4)]], uint device* sort_38 [[buffer(11)]], packed_float4 device* loads_38 [[buffer(12)]], packed_float4 device* frames_38 [[buffer(6)]], packed_float4 device* bodies_38 [[buffer(7)]], packed_float4 device* chunks_38 [[buffer(1)]], Record_natural_0 device* manifolds_38 [[buffer(10)]], packed_uint4 device* bonds_38 [[buffer(2)]], uint device* args_38 [[buffer(13)]], uint device* info_38 [[buffer(15)]], ScanParams_0 constant* scan_38 [[buffer(14)]], packed_float4 device* parts_38 [[buffer(3)]], packed_float4 device* colliders_38 [[buffer(8)]], packed_uint4 device* collider_info_38 [[buffer(9)]], packed_float4 device* view_chunks_38 [[buffer(17)]], ViewParams_0 constant* view_38 [[buffer(16)]], packed_float4 device* objects_38 [[buffer(18)]], uint device* shot_bodies_38 [[buffer(20)]], float device* lines_38 [[buffer(19)]], packed_float4 device* geometry_38 [[buffer(21)]], packed_float4 device* shots_38 [[buffer(22)]], packed_float4 device* lp_38 [[buffer(24)]], packed_float4 device* ext_41 [[buffer(23)]], packed_float4 device* engine_contacts_38 [[buffer(25)]], CrushParams_0 constant* crush_38 [[buffer(28)]], packed_float4 device* crush_rw_38 [[buffer(27)]], packed_float4 device* crush_tab_38 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_152;
    (&kernelContext_152)->params_0 = params_38;
    (&kernelContext_152)->atom_0 = atom_38;
    (&kernelContext_152)->work_0 = work_38;
    (&kernelContext_152)->sort_0 = sort_38;
    (&kernelContext_152)->loads_0 = loads_38;
    (&kernelContext_152)->frames_0 = frames_38;
    (&kernelContext_152)->bodies_0 = bodies_38;
    (&kernelContext_152)->chunks_0 = chunks_38;
    (&kernelContext_152)->manifolds_0 = manifolds_38;
    (&kernelContext_152)->bonds_0 = bonds_38;
    (&kernelContext_152)->args_0 = args_38;
    (&kernelContext_152)->info_0 = info_38;
    (&kernelContext_152)->scan_0 = scan_38;
    (&kernelContext_152)->parts_0 = parts_38;
    (&kernelContext_152)->colliders_0 = colliders_38;
    (&kernelContext_152)->collider_info_0 = collider_info_38;
    (&kernelContext_152)->view_chunks_0 = view_chunks_38;
    (&kernelContext_152)->view_0 = view_38;
    (&kernelContext_152)->objects_0 = objects_38;
    (&kernelContext_152)->shot_bodies_0 = shot_bodies_38;
    (&kernelContext_152)->lines_0 = lines_38;
    (&kernelContext_152)->geometry_0 = geometry_38;
    (&kernelContext_152)->shots_0 = shots_38;
    (&kernelContext_152)->lp_0 = lp_38;
    (&kernelContext_152)->ext_0 = ext_41;
    (&kernelContext_152)->engine_contacts_0 = engine_contacts_38;
    (&kernelContext_152)->crush_0 = crush_38;
    (&kernelContext_152)->crush_rw_0 = crush_rw_38;
    (&kernelContext_152)->crush_tab_0 = crush_tab_38;
    threadgroup array<uint, int(1024)> g_scan_38;
    (&kernelContext_152)->g_scan_0 = &g_scan_38;
    threadgroup array<float, int(64)> g_il_best_38;
    (&kernelContext_152)->g_il_best_0 = &g_il_best_38;
    threadgroup array<float, int(256)> g_gi_x_38;
    (&kernelContext_152)->g_gi_x_0 = &g_gi_x_38;
    threadgroup array<float, int(256)> g_gi_m_38;
    (&kernelContext_152)->g_gi_m_0 = &g_gi_m_38;
    threadgroup array<uint, int(1280)> g_gi_lo_38;
    (&kernelContext_152)->g_gi_lo_0 = &g_gi_lo_38;
    threadgroup array<uint, int(1280)> g_gi_hi_38;
    (&kernelContext_152)->g_gi_hi_0 = &g_gi_hi_38;
    uint b_45 = id_35.x;
    if(b_45 >= (params_38->body_count_0))
    {
        return;
    }
    uint _S1115 = a_lp_0(b_45, &kernelContext_152);
    uint w_7 = 0U;
    for(;;)
    {
        if(w_7 < 12U)
        {
        }
        else
        {
            break;
        }
        atomic_store_explicit((&kernelContext_152)->atom_0+(_S1115 + w_7), 0U, memory_order_relaxed);
        w_7 = w_7 + 1U;
    }
    atomic_store_explicit((&kernelContext_152)->atom_0+(_S1115 + 12U), 4294967295U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_152)->atom_0+(_S1115 + 13U), 0U, memory_order_relaxed);
    return;
}

uint st_f_0(uint k_35, uint state_0)
{
    return 22U * k_35 + state_0 + 6U;
}

uint lp_f_0(uint k_36)
{
    return st_f_0(k_36, 0U);
}

void add64w_0(uint at_18, float value_3, float scale_3, KernelContext_0 thread* kernelContext_153)
{
    float x_6 = round(value_3 * scale_3);
    float x_7;
    if(!((abs(x_6)) < 3.99999993722699776e+18f))
    {
        uint _S1116 = a_counters_1(kernelContext_153);
        uint _S1117 = atomic_fetch_or_explicit(kernelContext_153->atom_0+(_S1116 + 3U), 2U, memory_order_relaxed);
        x_7 = 0.0f;
    }
    else
    {
        x_7 = x_6;
    }
    float u_9 = abs(x_7);
    float h_6 = floor(u_9 * 2.32830643653869629e-10f);
    uint lo_4 = uint(u_9 - h_6 * 4.294967296e+09f);
    uint hi_4 = uint(h_6);
    uint lo_5;
    uint hi_5;
    if(x_7 < 0.0f)
    {
        uint lo_6 = ~lo_4 + 1U;
        uint _S1118 = ~hi_4;
        if(lo_6 == 0U)
        {
            lo_5 = 1U;
        }
        else
        {
            lo_5 = 0U;
        }
        uint _S1119 = _S1118 + lo_5;
        lo_5 = lo_6;
        hi_5 = _S1119;
    }
    else
    {
        lo_5 = lo_4;
        hi_5 = hi_4;
    }
    uint old_1 = atomic_fetch_add_explicit(kernelContext_153->atom_0+at_18, lo_5, memory_order_relaxed);
    uint carry_1;
    if((old_1 + lo_5) < old_1)
    {
        carry_1 = 1U;
    }
    else
    {
        carry_1 = 0U;
    }
    uint hi_6 = hi_5 + carry_1;
    if(hi_6 != 0U)
    {
        uint _S1120 = atomic_fetch_add_explicit(kernelContext_153->atom_0+(at_18 + 1U), hi_6, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_lp_sum(uint3 id_36 [[thread_position_in_grid]], FractureParams_0 constant* params_39 [[buffer(0)]], atomic<uint> device* atom_39 [[buffer(5)]], uint device* work_39 [[buffer(4)]], uint device* sort_39 [[buffer(11)]], packed_float4 device* loads_39 [[buffer(12)]], packed_float4 device* frames_39 [[buffer(6)]], packed_float4 device* bodies_39 [[buffer(7)]], packed_float4 device* chunks_39 [[buffer(1)]], Record_natural_0 device* manifolds_39 [[buffer(10)]], packed_uint4 device* bonds_39 [[buffer(2)]], uint device* args_39 [[buffer(13)]], uint device* info_39 [[buffer(15)]], ScanParams_0 constant* scan_39 [[buffer(14)]], packed_float4 device* parts_39 [[buffer(3)]], packed_float4 device* colliders_39 [[buffer(8)]], packed_uint4 device* collider_info_39 [[buffer(9)]], packed_float4 device* view_chunks_39 [[buffer(17)]], ViewParams_0 constant* view_39 [[buffer(16)]], packed_float4 device* objects_39 [[buffer(18)]], uint device* shot_bodies_39 [[buffer(20)]], float device* lines_39 [[buffer(19)]], packed_float4 device* geometry_39 [[buffer(21)]], packed_float4 device* shots_39 [[buffer(22)]], packed_float4 device* lp_39 [[buffer(24)]], packed_float4 device* ext_42 [[buffer(23)]], packed_float4 device* engine_contacts_39 [[buffer(25)]], CrushParams_0 constant* crush_39 [[buffer(28)]], packed_float4 device* crush_rw_39 [[buffer(27)]], packed_float4 device* crush_tab_39 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_154;
    (&kernelContext_154)->params_0 = params_39;
    (&kernelContext_154)->atom_0 = atom_39;
    (&kernelContext_154)->work_0 = work_39;
    (&kernelContext_154)->sort_0 = sort_39;
    (&kernelContext_154)->loads_0 = loads_39;
    (&kernelContext_154)->frames_0 = frames_39;
    (&kernelContext_154)->bodies_0 = bodies_39;
    (&kernelContext_154)->chunks_0 = chunks_39;
    (&kernelContext_154)->manifolds_0 = manifolds_39;
    (&kernelContext_154)->bonds_0 = bonds_39;
    (&kernelContext_154)->args_0 = args_39;
    (&kernelContext_154)->info_0 = info_39;
    (&kernelContext_154)->scan_0 = scan_39;
    (&kernelContext_154)->parts_0 = parts_39;
    (&kernelContext_154)->colliders_0 = colliders_39;
    (&kernelContext_154)->collider_info_0 = collider_info_39;
    (&kernelContext_154)->view_chunks_0 = view_chunks_39;
    (&kernelContext_154)->view_0 = view_39;
    (&kernelContext_154)->objects_0 = objects_39;
    (&kernelContext_154)->shot_bodies_0 = shot_bodies_39;
    (&kernelContext_154)->lines_0 = lines_39;
    (&kernelContext_154)->geometry_0 = geometry_39;
    (&kernelContext_154)->shots_0 = shots_39;
    (&kernelContext_154)->lp_0 = lp_39;
    (&kernelContext_154)->ext_0 = ext_42;
    (&kernelContext_154)->engine_contacts_0 = engine_contacts_39;
    (&kernelContext_154)->crush_0 = crush_39;
    (&kernelContext_154)->crush_rw_0 = crush_rw_39;
    (&kernelContext_154)->crush_tab_0 = crush_tab_39;
    threadgroup array<uint, int(1024)> g_scan_39;
    (&kernelContext_154)->g_scan_0 = &g_scan_39;
    threadgroup array<float, int(64)> g_il_best_39;
    (&kernelContext_154)->g_il_best_0 = &g_il_best_39;
    threadgroup array<float, int(256)> g_gi_x_39;
    (&kernelContext_154)->g_gi_x_0 = &g_gi_x_39;
    threadgroup array<float, int(256)> g_gi_m_39;
    (&kernelContext_154)->g_gi_m_0 = &g_gi_m_39;
    threadgroup array<uint, int(1280)> g_gi_lo_39;
    (&kernelContext_154)->g_gi_lo_0 = &g_gi_lo_39;
    threadgroup array<uint, int(1280)> g_gi_hi_39;
    (&kernelContext_154)->g_gi_hi_0 = &g_gi_hi_39;
    uint k_37 = id_36.x;
    if(k_37 >= (params_39->chunk_count_0))
    {
        return;
    }
    uint _S1121 = body_of_0(k_37, &kernelContext_154);
    thread Quat_0 q_29;
    thread float3 origin_7;
    structure_pose_0(_S1121, 7U * _S1121, &q_29, &origin_7, &kernelContext_154);
    thread Quat_0 _S1122 = q_29;
    Quat_0 _S1123 = conj_0(&_S1122);
    float4 _S1124 = float4(*((&kernelContext_154)->chunks_0+4U * k_37)) ;
    uint _S1125 = l_vec_0(&kernelContext_154);
    uint _S1126 = _S1125 + 2U * k_37;
    float3 _S1127 = (float4(*((&kernelContext_154)->loads_0+_S1126)) ).xyz;
    thread Quat_0 _S1128 = _S1123;
    float3 _S1129 = rotate_0(&_S1128, _S1127);
    float _S1130 = _S1124.w;
    float3 _S1131 = float3((&kernelContext_154)->params_0->gx_0, (&kernelContext_154)->params_0->gy_0, (&kernelContext_154)->params_0->gz_0);
    thread Quat_0 _S1132 = _S1123;
    float3 _S1133 = rotate_0(&_S1132, _S1131);
    float3 f_11 = _S1129 + float3(_S1130)  * _S1133;
    float3 _S1134 = (float4(*((&kernelContext_154)->loads_0+(_S1126 + 1U))) ).xyz;
    thread Quat_0 _S1135 = _S1123;
    float3 _S1136 = rotate_0(&_S1135, _S1134);
    uint _S1137 = lp_f_0(k_37);
    *((&kernelContext_154)->lp_0+_S1137) = packed_float4(float4(f_11, 0.0f)) ;
    *((&kernelContext_154)->lp_0+(_S1137 + 1U)) = packed_float4(float4(_S1136, 0.0f)) ;
    float3 _S1138 = _S1136 + cross(_S1124.xyz - (float4(*((&kernelContext_154)->frames_0+2U * _S1121)) ).xyz, f_11);
    uint _S1139 = a_lp_0(_S1121, &kernelContext_154);
    uint a_8 = 0U;
    for(;;)
    {
        if(a_8 < 3U)
        {
        }
        else
        {
            break;
        }
        uint _S1140 = 2U * a_8;
        add64w_0(_S1139 + _S1140, f_11[a_8], (&kernelContext_154)->params_0->lp_scale_0, &kernelContext_154);
        add64w_0(_S1139 + 6U + _S1140, _S1138[a_8], (&kernelContext_154)->params_0->lp_scale_0, &kernelContext_154);
        a_8 = a_8 + 1U;
    }
    uint _S1141 = atomic_fetch_min_explicit((&kernelContext_154)->atom_0+(_S1139 + 12U), k_37, memory_order_relaxed);
    if(((&kernelContext_154)->info_0[k_37] & 1U) != 0U)
    {
        atomic_store_explicit((&kernelContext_154)->atom_0+(_S1139 + 13U), 1U, memory_order_relaxed);
    }
    return;
}

float3 read64w3_0(uint at_19, float scale_4, KernelContext_0 thread* kernelContext_155)
{
    float _S1142 = read64_1(at_19, scale_4, kernelContext_155);
    float _S1143 = read64_1(at_19 + 2U, scale_4, kernelContext_155);
    float _S1144 = read64_1(at_19 + 4U, scale_4, kernelContext_155);
    return float3(_S1142, _S1143, _S1144);
}

[[kernel]] void fr_lp_relief(uint3 id_37 [[thread_position_in_grid]], FractureParams_0 constant* params_40 [[buffer(0)]], atomic<uint> device* atom_40 [[buffer(5)]], uint device* work_40 [[buffer(4)]], uint device* sort_40 [[buffer(11)]], packed_float4 device* loads_40 [[buffer(12)]], packed_float4 device* frames_40 [[buffer(6)]], packed_float4 device* bodies_40 [[buffer(7)]], packed_float4 device* chunks_40 [[buffer(1)]], Record_natural_0 device* manifolds_40 [[buffer(10)]], packed_uint4 device* bonds_40 [[buffer(2)]], uint device* args_40 [[buffer(13)]], uint device* info_40 [[buffer(15)]], ScanParams_0 constant* scan_40 [[buffer(14)]], packed_float4 device* parts_40 [[buffer(3)]], packed_float4 device* colliders_40 [[buffer(8)]], packed_uint4 device* collider_info_40 [[buffer(9)]], packed_float4 device* view_chunks_40 [[buffer(17)]], ViewParams_0 constant* view_40 [[buffer(16)]], packed_float4 device* objects_40 [[buffer(18)]], uint device* shot_bodies_40 [[buffer(20)]], float device* lines_40 [[buffer(19)]], packed_float4 device* geometry_40 [[buffer(21)]], packed_float4 device* shots_40 [[buffer(22)]], packed_float4 device* lp_40 [[buffer(24)]], packed_float4 device* ext_43 [[buffer(23)]], packed_float4 device* engine_contacts_40 [[buffer(25)]], CrushParams_0 constant* crush_40 [[buffer(28)]], packed_float4 device* crush_rw_40 [[buffer(27)]], packed_float4 device* crush_tab_40 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_156;
    (&kernelContext_156)->params_0 = params_40;
    (&kernelContext_156)->atom_0 = atom_40;
    (&kernelContext_156)->work_0 = work_40;
    (&kernelContext_156)->sort_0 = sort_40;
    (&kernelContext_156)->loads_0 = loads_40;
    (&kernelContext_156)->frames_0 = frames_40;
    (&kernelContext_156)->bodies_0 = bodies_40;
    (&kernelContext_156)->chunks_0 = chunks_40;
    (&kernelContext_156)->manifolds_0 = manifolds_40;
    (&kernelContext_156)->bonds_0 = bonds_40;
    (&kernelContext_156)->args_0 = args_40;
    (&kernelContext_156)->info_0 = info_40;
    (&kernelContext_156)->scan_0 = scan_40;
    (&kernelContext_156)->parts_0 = parts_40;
    (&kernelContext_156)->colliders_0 = colliders_40;
    (&kernelContext_156)->collider_info_0 = collider_info_40;
    (&kernelContext_156)->view_chunks_0 = view_chunks_40;
    (&kernelContext_156)->view_0 = view_40;
    (&kernelContext_156)->objects_0 = objects_40;
    (&kernelContext_156)->shot_bodies_0 = shot_bodies_40;
    (&kernelContext_156)->lines_0 = lines_40;
    (&kernelContext_156)->geometry_0 = geometry_40;
    (&kernelContext_156)->shots_0 = shots_40;
    (&kernelContext_156)->lp_0 = lp_40;
    (&kernelContext_156)->ext_0 = ext_43;
    (&kernelContext_156)->engine_contacts_0 = engine_contacts_40;
    (&kernelContext_156)->crush_0 = crush_40;
    (&kernelContext_156)->crush_rw_0 = crush_rw_40;
    (&kernelContext_156)->crush_tab_0 = crush_tab_40;
    threadgroup array<uint, int(1024)> g_scan_40;
    (&kernelContext_156)->g_scan_0 = &g_scan_40;
    threadgroup array<float, int(64)> g_il_best_40;
    (&kernelContext_156)->g_il_best_0 = &g_il_best_40;
    threadgroup array<float, int(256)> g_gi_x_40;
    (&kernelContext_156)->g_gi_x_0 = &g_gi_x_40;
    threadgroup array<float, int(256)> g_gi_m_40;
    (&kernelContext_156)->g_gi_m_0 = &g_gi_m_40;
    threadgroup array<uint, int(1280)> g_gi_lo_40;
    (&kernelContext_156)->g_gi_lo_0 = &g_gi_lo_40;
    threadgroup array<uint, int(1280)> g_gi_hi_40;
    (&kernelContext_156)->g_gi_hi_0 = &g_gi_hi_40;
    uint k_38 = id_37.x;
    if(k_38 >= (params_40->chunk_count_0))
    {
        return;
    }
    uint _S1145 = body_of_0(k_38, &kernelContext_156);
    uint _S1146 = a_lp_0(_S1145, &kernelContext_156);
    uint _S1147 = atomic_load_explicit((&kernelContext_156)->atom_0+(_S1146 + 13U), memory_order_relaxed);
    bool supported_0 = _S1147 != 0U;
    bool fixed_1;
    if(((&kernelContext_156)->info_0[k_38] & 1U) != 0U)
    {
        fixed_1 = true;
    }
    else
    {
        if(!supported_0)
        {
            uint _S1148 = atomic_load_explicit((&kernelContext_156)->atom_0+(_S1146 + 12U), memory_order_relaxed);
            fixed_1 = _S1148 == k_38;
        }
        else
        {
            fixed_1 = false;
        }
    }
    uint _S1149 = lp_f_0(k_38);
    thread float4 f_12 = float4(*((&kernelContext_156)->lp_0+_S1149)) ;
    uint _S1150 = _S1149 + 1U;
    thread float4 t_12 = float4(*((&kernelContext_156)->lp_0+_S1150)) ;
    uint b_46 = 7U * _S1145;
    float inv_mass_6 = (float4(*((&kernelContext_156)->bodies_0+b_46)) ).w;
    bool _S1151;
    if(!supported_0)
    {
        _S1151 = inv_mass_6 > 0.0f;
    }
    else
    {
        _S1151 = false;
    }
    if(_S1151)
    {
        float3 _S1152 = read64w3_0(_S1146, (&kernelContext_156)->params_0->lp_scale_0, &kernelContext_156);
        float3 _S1153 = read64w3_0(_S1146 + 6U, (&kernelContext_156)->params_0->lp_scale_0, &kernelContext_156);
        uint _S1154 = 2U * _S1145;
        Quat_0 p_17 = quat_of_0(float4(*((&kernelContext_156)->frames_0+(_S1154 + 1U))) );
        float3 _S1155 = (float4(*((&kernelContext_156)->bodies_0+(b_46 + 2U))) ).xyz;
        thread Quat_0 _S1156 = p_17;
        Quat_0 _S1157 = conj_0(&_S1156);
        thread Quat_0 _S1158 = _S1157;
        float3 _S1159 = rotate_0(&_S1158, _S1153);
        float3 _S1160 = _S1155 * _S1159;
        thread Quat_0 _S1161 = p_17;
        float3 _S1162 = rotate_0(&_S1161, _S1160);
        uint _S1163 = 4U * k_38;
        float4 _S1164 = float4(*((&kernelContext_156)->chunks_0+_S1163)) ;
        float4 _S1165 = float4(*((&kernelContext_156)->chunks_0+(_S1163 + 1U))) ;
        float4 _S1166 = float4(*((&kernelContext_156)->chunks_0+(_S1163 + 2U))) ;
        f_12.xyz = f_12.xyz - float3(_S1164.w)  * (_S1152 * float3(inv_mass_6)  + cross(_S1162, _S1164.xyz - (float4(*((&kernelContext_156)->frames_0+_S1154)) ).xyz));
        float _S1167 = _S1162.x;
        float _S1168 = _S1165.w;
        float _S1169 = _S1162.y;
        float _S1170 = _S1166.x;
        float _S1171 = _S1162.z;
        float _S1172 = _S1166.y;
        t_12.xyz = t_12.xyz - float3(_S1165.x * _S1167 + _S1168 * _S1169 + _S1170 * _S1171, _S1168 * _S1167 + _S1165.y * _S1169 + _S1172 * _S1171, _S1170 * _S1167 + _S1172 * _S1169 + _S1165.z * _S1171);
    }
    float _S1173;
    if(fixed_1)
    {
        _S1173 = 1.0f;
    }
    else
    {
        _S1173 = 0.0f;
    }
    f_12.w = _S1173;
    *((&kernelContext_156)->lp_0+_S1149) = packed_float4(f_12) ;
    *((&kernelContext_156)->lp_0+_S1150) = packed_float4(t_12) ;
    return;
}

uint adj_bond_0(uint at_20, KernelContext_0 thread* kernelContext_157)
{
    return (as_type<uint>(((float4(*(kernelContext_157->ext_0+(kernelContext_157->params_0->ext_adj_0 + at_20 / 4U))) )[at_20 % 4U])));
}

uint lp_intact_0(uint k_39, KernelContext_0 thread* kernelContext_158)
{
    float4 _S1174 = float4(*(kernelContext_158->ext_0+(kernelContext_158->params_0->ext_chunks_0 + 4U * k_39))) ;
    uint _S1175 = (as_type<uint>((_S1174.x)));
    uint _S1176 = (as_type<uint>((_S1174.y)));
    uint e_5 = 0U;
    uint intact_0 = 0U;
    for(;;)
    {
        if(e_5 < _S1176)
        {
        }
        else
        {
            break;
        }
        uint _S1177 = w_alive_0(kernelContext_158);
        uint _S1178 = adj_bond_0(_S1175 + e_5, kernelContext_158);
        uint _S1179;
        if((*(kernelContext_158->work_0+(_S1177 + _S1178))) != 0U)
        {
            _S1179 = 1U;
        }
        else
        {
            _S1179 = 0U;
        }
        uint intact_1 = intact_0 + _S1179;
        e_5 = e_5 + 1U;
        intact_0 = intact_1;
    }
    return intact_0;
}

uint lp_l_0(uint k_40)
{
    return 22U * k_40 + 8U;
}

struct JointBond_0
{
    float4 geom0_0;
    float4 geom1_0;
    float4 stiff0_0;
    float4 stiff1_0;
    float4 rebar0_0;
    float4 rebar1_0;
    uint4 ids_3;
};

struct LpBond_0
{
    float3 centroid_0;
    float3 n_6;
    float3 t1_2;
    float3 t2_0;
    JointBond_0 law_0;
};

LpBond_0 lp_bond_0(uint i_19, KernelContext_0 thread* kernelContext_159)
{
    uint o_8 = 10U * i_19;
    thread LpBond_0 b_47;
    (&b_47)->centroid_0 = (float4(*(kernelContext_159->ext_0+o_8)) ).xyz;
    float3 _S1180 = (float4(*(kernelContext_159->ext_0+(o_8 + 1U))) ).xyz;
    (&b_47)->n_6 = _S1180;
    float3 _S1181 = (float4(*(kernelContext_159->ext_0+(o_8 + 2U))) ).xyz;
    (&b_47)->t1_2 = _S1181;
    (&b_47)->t2_0 = cross(_S1180, _S1181);
    (&(&b_47)->law_0)->geom0_0 = float4(*(kernelContext_159->ext_0+(o_8 + 3U))) ;
    (&(&b_47)->law_0)->geom1_0 = float4(*(kernelContext_159->ext_0+(o_8 + 4U))) ;
    (&(&b_47)->law_0)->stiff0_0 = float4(*(kernelContext_159->ext_0+(o_8 + 5U))) ;
    (&(&b_47)->law_0)->stiff1_0 = float4(*(kernelContext_159->ext_0+(o_8 + 6U))) ;
    (&(&b_47)->law_0)->rebar0_0 = float4(*(kernelContext_159->ext_0+(o_8 + 7U))) ;
    (&(&b_47)->law_0)->rebar1_0 = float4(*(kernelContext_159->ext_0+(o_8 + 8U))) ;
    (&(&b_47)->law_0)->ids_3 = (as_type<uint4>((float4(*(kernelContext_159->ext_0+(o_8 + 9U))) )));
    return b_47;
}

uint tri_0(uint i_20, uint j_8)
{
    return i_20 * (i_20 + 1U) / 2U + j_8;
}

bool lp_factor_shifted_0(uint k_41, const array<array<float, int(6)>, int(6)> thread* d_24, uint intact_2, KernelContext_0 thread* kernelContext_160)
{
    uint j2_0;
    float s_11;
    float s_12;
    float _S1182 = max((*d_24)[int(0)][int(0)], max((*d_24)[int(1)][int(1)], (*d_24)[int(2)][int(2)]));
    float _S1183 = max((*d_24)[int(3)][int(3)], max((*d_24)[int(4)][int(4)], (*d_24)[int(5)][int(5)]));
    bool ok_0;
    if(!(_S1182 > 0.0f))
    {
        ok_0 = true;
    }
    else
    {
        ok_0 = !(_S1183 > 0.0f);
    }
    if(ok_0)
    {
        return false;
    }
    uint attempt_0 = 0U;
    float shift_0 = 9.99999997475242708e-07f;
    for(;;)
    {
        if(attempt_0 < 4U)
        {
        }
        else
        {
            break;
        }
        thread array<float, int(21)> l_0;
        uint z0_0 = 0U;
        for(;;)
        {
            if(z0_0 < 21U)
            {
            }
            else
            {
                break;
            }
            l_0[z0_0] = 0.0f;
            z0_0 = z0_0 + 1U;
        }
        ok_0 = true;
        uint i2_0 = 0U;
        for(;;)
        {
            if(i2_0 < 6U)
            {
            }
            else
            {
                break;
            }
            bool ok_1 = ok_0;
            j2_0 = 0U;
            for(;;)
            {
                if(j2_0 <= i2_0)
                {
                }
                else
                {
                    break;
                }
                float _S1184 = (*d_24)[i2_0][j2_0];
                bool _S1185 = i2_0 == j2_0;
                if(_S1185)
                {
                    if(i2_0 < 3U)
                    {
                        s_11 = _S1182;
                    }
                    else
                    {
                        s_11 = _S1183;
                    }
                    s_11 = _S1184 + shift_0 * s_11;
                }
                else
                {
                    s_11 = _S1184;
                }
                uint p3_0 = 0U;
                s_12 = s_11;
                for(;;)
                {
                    if(p3_0 < j2_0)
                    {
                    }
                    else
                    {
                        break;
                    }
                    float s_13 = s_12 - l_0[tri_0(i2_0, p3_0)] * l_0[tri_0(j2_0, p3_0)];
                    p3_0 = p3_0 + 1U;
                    s_12 = s_13;
                }
                if(_S1185)
                {
                    bool _S1186;
                    if(ok_1)
                    {
                        _S1186 = s_12 > 0.0f;
                    }
                    else
                    {
                        _S1186 = false;
                    }
                    l_0[tri_0(i2_0, i2_0)] = sqrt(max(s_12, 1.00000000317107685e-30f));
                    ok_1 = _S1186;
                }
                else
                {
                    l_0[tri_0(i2_0, j2_0)] = s_12 / l_0[tri_0(j2_0, j2_0)];
                }
                j2_0 = j2_0 + 1U;
            }
            uint _S1187 = i2_0 + 1U;
            ok_0 = ok_1;
            i2_0 = _S1187;
        }
        if(ok_0)
        {
            j2_0 = 0U;
            for(;;)
            {
                if(j2_0 < 6U)
                {
                }
                else
                {
                    break;
                }
                packed_float4 device* _S1188 = kernelContext_160->lp_0+(lp_l_0(k_41) + j2_0);
                uint _S1189 = 4U * j2_0;
                float _S1190 = l_0[_S1189];
                uint _S1191 = _S1189 + 1U;
                if(_S1191 < 21U)
                {
                    shift_0 = l_0[_S1191];
                }
                else
                {
                    shift_0 = 0.0f;
                }
                uint _S1192 = _S1189 + 2U;
                if(_S1192 < 21U)
                {
                    s_11 = l_0[_S1192];
                }
                else
                {
                    s_11 = 0.0f;
                }
                if(j2_0 == 5U)
                {
                    s_12 = (as_type<float>((intact_2 + 1U)));
                }
                else
                {
                    s_12 = l_0[_S1189 + 3U];
                }
                *_S1188 = packed_float4(float4(_S1190, shift_0, s_11, s_12)) ;
                j2_0 = j2_0 + 1U;
            }
            return true;
        }
        float shift_1 = shift_0 * 10.0f;
        attempt_0 = attempt_0 + 1U;
        shift_0 = shift_1;
    }
    return false;
}

bool lp_factor_0(uint k_42, KernelContext_0 thread* kernelContext_161)
{
    uint q_30;
    uint a_9;
    uint p2_0;
    uint q2_0;
    uint a2_0;
    float s_14;
    uint _S1193 = lp_intact_0(k_42, kernelContext_161);
    uint _S1194 = lp_l_0(k_42);
    uint _S1195 = _S1193 + 1U;
    if((as_type<uint>(((float4(*(kernelContext_161->lp_0+(_S1194 + 5U))) ).w))) == _S1195)
    {
        return true;
    }
    thread array<array<float, int(6)>, int(6)> d_25;
    uint p_18 = 0U;
    for(;;)
    {
        if(p_18 < 6U)
        {
        }
        else
        {
            break;
        }
        q_30 = 0U;
        for(;;)
        {
            if(q_30 < 6U)
            {
            }
            else
            {
                break;
            }
            d_25[p_18][q_30] = 0.0f;
            q_30 = q_30 + 1U;
        }
        p_18 = p_18 + 1U;
    }
    uint _S1196 = 4U * k_42;
    float4 _S1197 = float4(*(kernelContext_161->ext_0+(kernelContext_161->params_0->ext_chunks_0 + _S1196))) ;
    uint _S1198 = (as_type<uint>((_S1197.x)));
    uint _S1199 = (as_type<uint>((_S1197.y)));
    q_30 = 0U;
    for(;;)
    {
        if(q_30 < _S1199)
        {
        }
        else
        {
            break;
        }
        uint _S1200 = adj_bond_0(_S1198 + q_30, kernelContext_161);
        uint _S1201 = w_alive_0(kernelContext_161);
        if((*(kernelContext_161->work_0+(_S1201 + _S1200))) == 0U)
        {
            q_30 = q_30 + 1U;
            continue;
        }
        LpBond_0 _S1202 = lp_bond_0(_S1200, kernelContext_161);
        float3 _S1203 = _S1202.centroid_0 - (float4(*(kernelContext_161->chunks_0+_S1196)) ).xyz;
        float _S1204 = _S1202.law_0.stiff0_0.y;
        array<float, int(6)> _S1205 = { { _S1204, _S1204, _S1202.law_0.stiff0_0.x, _S1202.law_0.stiff0_0.z, _S1202.law_0.stiff0_0.w, _S1202.law_0.stiff1_0.x } };
        array<float3, int(3)> _S1206 = { { _S1202.t1_2, _S1202.t2_0, _S1202.n_6 } };
        thread array<array<float, int(6)>, int(6)> j_9;
        a_9 = 0U;
        for(;;)
        {
            if(a_9 < 3U)
            {
            }
            else
            {
                break;
            }
            float3 c_23 = cross(_S1203, _S1206[a_9]);
            float _S1207 = _S1206[a_9].x;
            j_9[a_9][int(0)] = _S1207;
            float _S1208 = _S1206[a_9].y;
            j_9[a_9][int(1)] = _S1208;
            float _S1209 = _S1206[a_9].z;
            j_9[a_9][int(2)] = _S1209;
            j_9[a_9][int(3)] = c_23.x;
            j_9[a_9][int(4)] = c_23.y;
            j_9[a_9][int(5)] = c_23.z;
            j_9[3U + a_9][int(0)] = 0.0f;
            j_9[3U + a_9][int(1)] = 0.0f;
            j_9[3U + a_9][int(2)] = 0.0f;
            j_9[3U + a_9][int(3)] = _S1207;
            j_9[3U + a_9][int(4)] = _S1208;
            j_9[3U + a_9][int(5)] = _S1209;
            a_9 = a_9 + 1U;
        }
        p2_0 = 0U;
        for(;;)
        {
            if(p2_0 < 6U)
            {
            }
            else
            {
                break;
            }
            q2_0 = 0U;
            for(;;)
            {
                if(q2_0 < 6U)
                {
                }
                else
                {
                    break;
                }
                a2_0 = 0U;
                s_14 = 0.0f;
                for(;;)
                {
                    if(a2_0 < 6U)
                    {
                    }
                    else
                    {
                        break;
                    }
                    float s_15 = s_14 + j_9[a2_0][p2_0] * _S1205[a2_0] * j_9[a2_0][q2_0];
                    a2_0 = a2_0 + 1U;
                    s_14 = s_15;
                }
                d_25[p2_0][q2_0] = d_25[p2_0][q2_0] + s_14;
                q2_0 = q2_0 + 1U;
            }
            p2_0 = p2_0 + 1U;
        }
        q_30 = q_30 + 1U;
    }
    thread array<float, int(21)> l_1;
    a_9 = 0U;
    for(;;)
    {
        if(a_9 < 21U)
        {
        }
        else
        {
            break;
        }
        l_1[a_9] = 0.0f;
        a_9 = a_9 + 1U;
    }
    bool ok_2 = true;
    p2_0 = 0U;
    for(;;)
    {
        if(p2_0 < 6U)
        {
        }
        else
        {
            break;
        }
        bool ok_3 = ok_2;
        q2_0 = 0U;
        for(;;)
        {
            if(q2_0 <= p2_0)
            {
            }
            else
            {
                break;
            }
            a2_0 = 0U;
            s_14 = d_25[p2_0][q2_0];
            for(;;)
            {
                if(a2_0 < q2_0)
                {
                }
                else
                {
                    break;
                }
                float s_16 = s_14 - l_1[tri_0(p2_0, a2_0)] * l_1[tri_0(q2_0, a2_0)];
                a2_0 = a2_0 + 1U;
                s_14 = s_16;
            }
            if(p2_0 == q2_0)
            {
                bool _S1210;
                if(ok_3)
                {
                    _S1210 = s_14 > 0.0f;
                }
                else
                {
                    _S1210 = false;
                }
                l_1[tri_0(p2_0, p2_0)] = sqrt(max(s_14, 1.00000000317107685e-30f));
                ok_3 = _S1210;
            }
            else
            {
                l_1[tri_0(p2_0, q2_0)] = s_14 / l_1[tri_0(q2_0, q2_0)];
            }
            q2_0 = q2_0 + 1U;
        }
        uint _S1211 = p2_0 + 1U;
        ok_2 = ok_3;
        p2_0 = _S1211;
    }
    if(!ok_2)
    {
        thread array<array<float, int(6)>, int(6)> _S1212 = d_25;
        bool _S1213 = lp_factor_shifted_0(k_42, &_S1212, _S1193, kernelContext_161);
        return _S1213;
    }
    q2_0 = 0U;
    for(;;)
    {
        if(q2_0 < 6U)
        {
        }
        else
        {
            break;
        }
        packed_float4 device* _S1214 = kernelContext_161->lp_0+(_S1194 + q2_0);
        uint _S1215 = 4U * q2_0;
        float _S1216 = l_1[_S1215];
        uint _S1217 = _S1215 + 1U;
        if(_S1217 < 21U)
        {
            s_14 = l_1[_S1217];
        }
        else
        {
            s_14 = 0.0f;
        }
        uint _S1218 = _S1215 + 2U;
        float _S1219;
        if(_S1218 < 21U)
        {
            _S1219 = l_1[_S1218];
        }
        else
        {
            _S1219 = 0.0f;
        }
        float _S1220;
        if(q2_0 == 5U)
        {
            _S1220 = (as_type<float>((_S1195)));
        }
        else
        {
            _S1220 = l_1[_S1215 + 3U];
        }
        *_S1214 = packed_float4(float4(_S1216, s_14, _S1219, _S1220)) ;
        q2_0 = q2_0 + 1U;
    }
    return true;
}

[[kernel]] void fr_lp_block(uint3 id_38 [[thread_position_in_grid]], FractureParams_0 constant* params_41 [[buffer(0)]], atomic<uint> device* atom_41 [[buffer(5)]], uint device* work_41 [[buffer(4)]], uint device* sort_41 [[buffer(11)]], packed_float4 device* loads_41 [[buffer(12)]], packed_float4 device* frames_41 [[buffer(6)]], packed_float4 device* bodies_41 [[buffer(7)]], packed_float4 device* chunks_41 [[buffer(1)]], Record_natural_0 device* manifolds_41 [[buffer(10)]], packed_uint4 device* bonds_41 [[buffer(2)]], uint device* args_41 [[buffer(13)]], uint device* info_41 [[buffer(15)]], ScanParams_0 constant* scan_41 [[buffer(14)]], packed_float4 device* parts_41 [[buffer(3)]], packed_float4 device* colliders_41 [[buffer(8)]], packed_uint4 device* collider_info_41 [[buffer(9)]], packed_float4 device* view_chunks_41 [[buffer(17)]], ViewParams_0 constant* view_41 [[buffer(16)]], packed_float4 device* objects_41 [[buffer(18)]], uint device* shot_bodies_41 [[buffer(20)]], float device* lines_41 [[buffer(19)]], packed_float4 device* geometry_41 [[buffer(21)]], packed_float4 device* shots_41 [[buffer(22)]], packed_float4 device* lp_41 [[buffer(24)]], packed_float4 device* ext_44 [[buffer(23)]], packed_float4 device* engine_contacts_41 [[buffer(25)]], CrushParams_0 constant* crush_41 [[buffer(28)]], packed_float4 device* crush_rw_41 [[buffer(27)]], packed_float4 device* crush_tab_41 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_162;
    (&kernelContext_162)->params_0 = params_41;
    (&kernelContext_162)->atom_0 = atom_41;
    (&kernelContext_162)->work_0 = work_41;
    (&kernelContext_162)->sort_0 = sort_41;
    (&kernelContext_162)->loads_0 = loads_41;
    (&kernelContext_162)->frames_0 = frames_41;
    (&kernelContext_162)->bodies_0 = bodies_41;
    (&kernelContext_162)->chunks_0 = chunks_41;
    (&kernelContext_162)->manifolds_0 = manifolds_41;
    (&kernelContext_162)->bonds_0 = bonds_41;
    (&kernelContext_162)->args_0 = args_41;
    (&kernelContext_162)->info_0 = info_41;
    (&kernelContext_162)->scan_0 = scan_41;
    (&kernelContext_162)->parts_0 = parts_41;
    (&kernelContext_162)->colliders_0 = colliders_41;
    (&kernelContext_162)->collider_info_0 = collider_info_41;
    (&kernelContext_162)->view_chunks_0 = view_chunks_41;
    (&kernelContext_162)->view_0 = view_41;
    (&kernelContext_162)->objects_0 = objects_41;
    (&kernelContext_162)->shot_bodies_0 = shot_bodies_41;
    (&kernelContext_162)->lines_0 = lines_41;
    (&kernelContext_162)->geometry_0 = geometry_41;
    (&kernelContext_162)->shots_0 = shots_41;
    (&kernelContext_162)->lp_0 = lp_41;
    (&kernelContext_162)->ext_0 = ext_44;
    (&kernelContext_162)->engine_contacts_0 = engine_contacts_41;
    (&kernelContext_162)->crush_0 = crush_41;
    (&kernelContext_162)->crush_rw_0 = crush_rw_41;
    (&kernelContext_162)->crush_tab_0 = crush_tab_41;
    threadgroup array<uint, int(1024)> g_scan_41;
    (&kernelContext_162)->g_scan_0 = &g_scan_41;
    threadgroup array<float, int(64)> g_il_best_41;
    (&kernelContext_162)->g_il_best_0 = &g_il_best_41;
    threadgroup array<float, int(256)> g_gi_x_41;
    (&kernelContext_162)->g_gi_x_0 = &g_gi_x_41;
    threadgroup array<float, int(256)> g_gi_m_41;
    (&kernelContext_162)->g_gi_m_0 = &g_gi_m_41;
    threadgroup array<uint, int(1280)> g_gi_lo_41;
    (&kernelContext_162)->g_gi_lo_0 = &g_gi_lo_41;
    threadgroup array<uint, int(1280)> g_gi_hi_41;
    (&kernelContext_162)->g_gi_hi_0 = &g_gi_hi_41;
    uint k_43 = id_38.x;
    bool _S1221;
    if(k_43 >= (params_41->chunk_count_0))
    {
        _S1221 = true;
    }
    else
    {
        _S1221 = ((float4(*((&kernelContext_162)->lp_0+lp_f_0(k_43))) ).w) != 0.0f;
    }
    if(_S1221)
    {
        return;
    }
    bool _S1222 = lp_factor_0(k_43, &kernelContext_162);
    if(!_S1222)
    {
        (*((&kernelContext_162)->lp_0+lp_f_0(k_43)))[int(3)] = 1.0f;
        uint _S1223 = a_counters_1(&kernelContext_162);
        uint _S1224 = atomic_fetch_or_explicit((&kernelContext_162)->atom_0+(_S1223 + 3U), 64U, memory_order_relaxed);
    }
    return;
}

uint st_x_0(uint k_44, uint state_1, uint copy_0)
{
    return 22U * k_44 + state_1 + 2U * copy_0;
}

uint st_d_0(uint k_45, uint state_2)
{
    return 22U * k_45 + state_2 + 4U;
}

float4 lp_side_0(uint i_21, KernelContext_0 thread* kernelContext_163)
{
    return float4(*(kernelContext_163->ext_0+(kernelContext_163->params_0->ext_sides_0 + i_21))) ;
}

void st_sweep_0(uint k_46, uint state_3, uint from_1, float c1_1, float c2_1, KernelContext_0 thread* kernelContext_164)
{
    uint ka_0;
    uint kb_0;
    float s_17;
    uint to_1 = 1U - from_1;
    uint _S1225 = st_x_0(k_46, state_3, from_1);
    float4 _S1226 = float4(*(kernelContext_164->lp_0+_S1225)) ;
    float4 _S1227 = float4(*(kernelContext_164->lp_0+(_S1225 + 1U))) ;
    uint _S1228 = st_f_0(k_46, state_3);
    float4 _S1229 = float4(*(kernelContext_164->lp_0+_S1228)) ;
    if((_S1229.w) != 0.0f)
    {
        uint _S1230 = st_x_0(k_46, state_3, to_1);
        *(kernelContext_164->lp_0+_S1230) = packed_float4(_S1226) ;
        *(kernelContext_164->lp_0+(_S1230 + 1U)) = packed_float4(_S1227) ;
        uint _S1231 = st_d_0(k_46, state_3);
        packed_float4 _S1232 = packed_float4(float4(0.0f) ) ;
        *(kernelContext_164->lp_0+_S1231) = _S1232;
        *(kernelContext_164->lp_0+(_S1231 + 1U)) = _S1232;
        return;
    }
    float _S1233 = _S1229.y;
    float _S1234 = _S1229.z;
    thread array<float, int(6)> r_25;
    r_25[int(0)] = _S1229.x;
    r_25[int(1)] = _S1233;
    r_25[int(2)] = _S1234;
    r_25[int(3)] = 0.0f;
    r_25[int(4)] = 0.0f;
    r_25[int(5)] = 0.0f;
    float3 t_13 = (float4(*(kernelContext_164->lp_0+(_S1228 + 1U))) ).xyz;
    r_25[int(3)] = t_13.x;
    r_25[int(4)] = t_13.y;
    r_25[int(5)] = t_13.z;
    float4 _S1235 = float4(*(kernelContext_164->ext_0+(kernelContext_164->params_0->ext_chunks_0 + 4U * k_46))) ;
    uint _S1236 = (as_type<uint>((_S1235.x)));
    uint _S1237 = (as_type<uint>((_S1235.y)));
    uint e_6 = 0U;
    for(;;)
    {
        if(e_6 < _S1237)
        {
        }
        else
        {
            break;
        }
        uint _S1238 = 5U * (_S1236 + e_6);
        float4 _S1239 = lp_side_0(_S1238, kernelContext_164);
        uint _S1240 = w_alive_0(kernelContext_164);
        if((*(kernelContext_164->work_0+(_S1240 + (as_type<uint>((_S1239.w)))))) == 0U)
        {
            e_6 = e_6 + 1U;
            continue;
        }
        float4 _S1241 = lp_side_0(_S1238 + 1U, kernelContext_164);
        float4 _S1242 = lp_side_0(_S1238 + 2U, kernelContext_164);
        float4 _S1243 = lp_side_0(_S1238 + 3U, kernelContext_164);
        float4 _S1244 = lp_side_0(_S1238 + 4U, kernelContext_164);
        bool first_side_0 = (_S1244.w) != 0.0f;
        if(first_side_0)
        {
            ka_0 = k_46;
        }
        else
        {
            ka_0 = (as_type<uint>((_S1241.w)));
        }
        if(first_side_0)
        {
            kb_0 = (as_type<uint>((_S1241.w)));
        }
        else
        {
            kb_0 = k_46;
        }
        float3 ra_0 = _S1239.xyz;
        float3 rb_0 = _S1241.xyz;
        float3 t1_3 = _S1242.xyz;
        float3 n_7 = _S1243.xyz;
        float3 t2_1 = cross(n_7, t1_3);
        uint _S1245 = st_x_0(ka_0, state_3, from_1);
        uint _S1246 = st_x_0(kb_0, state_3, from_1);
        float3 _S1247 = (float4(*(kernelContext_164->lp_0+(_S1246 + 1U))) ).xyz;
        float3 _S1248 = (float4(*(kernelContext_164->lp_0+(_S1245 + 1U))) ).xyz;
        float3 delta_0 = (float4(*(kernelContext_164->lp_0+_S1246)) ).xyz + cross(_S1247, rb_0) - ((float4(*(kernelContext_164->lp_0+_S1245)) ).xyz + cross(_S1248, ra_0));
        float3 phi_0 = _S1247 - _S1248;
        float _S1249 = _S1242.w;
        float3 fb_0 = t1_3 * float3((_S1249 * dot(delta_0, t1_3)))  + t2_1 * float3((_S1249 * dot(delta_0, t2_1)))  + n_7 * float3((_S1243.w * dot(delta_0, n_7))) ;
        float3 mb_0 = t1_3 * float3((_S1244.x * dot(phi_0, t1_3)))  + t2_1 * float3((_S1244.y * dot(phi_0, t2_1)))  + n_7 * float3((_S1244.z * dot(phi_0, n_7))) ;
        float3 arm_0;
        if(first_side_0)
        {
            arm_0 = ra_0;
        }
        else
        {
            arm_0 = rb_0;
        }
        float3 lf_0;
        if(first_side_0)
        {
            lf_0 = fb_0;
        }
        else
        {
            lf_0 = - fb_0;
        }
        float3 _S1250;
        if(first_side_0)
        {
            _S1250 = mb_0;
        }
        else
        {
            _S1250 = - mb_0;
        }
        float3 lm_0 = _S1250 + cross(arm_0, lf_0);
        r_25[int(0)] = r_25[int(0)] + lf_0.x;
        r_25[int(1)] = r_25[int(1)] + lf_0.y;
        r_25[int(2)] = r_25[int(2)] + lf_0.z;
        r_25[int(3)] = r_25[int(3)] + lm_0.x;
        r_25[int(4)] = r_25[int(4)] + lm_0.y;
        r_25[int(5)] = r_25[int(5)] + lm_0.z;
        e_6 = e_6 + 1U;
    }
    thread array<float, int(21)> l_2;
    ka_0 = 0U;
    for(;;)
    {
        if(ka_0 < 21U)
        {
        }
        else
        {
            break;
        }
        l_2[ka_0] = 0.0f;
        ka_0 = ka_0 + 1U;
    }
    kb_0 = 0U;
    for(;;)
    {
        if(kb_0 < 6U)
        {
        }
        else
        {
            break;
        }
        float4 _S1251 = float4(*(kernelContext_164->lp_0+(lp_l_0(k_46) + kb_0))) ;
        uint _S1252 = 4U * kb_0;
        l_2[_S1252] = _S1251.x;
        uint _S1253 = _S1252 + 1U;
        if(_S1253 < 21U)
        {
            l_2[_S1253] = _S1251.y;
        }
        uint _S1254 = _S1252 + 2U;
        if(_S1254 < 21U)
        {
            l_2[_S1254] = _S1251.z;
        }
        uint _S1255 = _S1252 + 3U;
        if(_S1255 < 21U)
        {
            l_2[_S1255] = _S1251.w;
        }
        kb_0 = kb_0 + 1U;
    }
    thread array<float, int(6)> y_2;
    y_2[int(0)] = 0.0f;
    y_2[int(1)] = 0.0f;
    y_2[int(2)] = 0.0f;
    y_2[int(3)] = 0.0f;
    y_2[int(4)] = 0.0f;
    y_2[int(5)] = 0.0f;
    uint i2_1 = 0U;
    for(;;)
    {
        if(i2_1 < 6U)
        {
        }
        else
        {
            break;
        }
        uint p_19 = 0U;
        s_17 = r_25[i2_1];
        for(;;)
        {
            if(p_19 < i2_1)
            {
            }
            else
            {
                break;
            }
            float s_18 = s_17 - l_2[tri_0(i2_1, p_19)] * y_2[p_19];
            p_19 = p_19 + 1U;
            s_17 = s_18;
        }
        y_2[i2_1] = s_17 / l_2[tri_0(i2_1, i2_1)];
        i2_1 = i2_1 + 1U;
    }
    thread array<float, int(6)> z_3;
    z_3[int(0)] = 0.0f;
    z_3[int(1)] = 0.0f;
    z_3[int(2)] = 0.0f;
    z_3[int(3)] = 0.0f;
    z_3[int(4)] = 0.0f;
    z_3[int(5)] = 0.0f;
    int i3_0 = int(5);
    for(;;)
    {
        if(i3_0 >= int(0))
        {
        }
        else
        {
            break;
        }
        int p2_1 = i3_0 + int(1);
        s_17 = y_2[i3_0];
        for(;;)
        {
            if(p2_1 < int(6))
            {
            }
            else
            {
                break;
            }
            float s_19 = s_17 - l_2[tri_0(uint(p2_1), uint(i3_0))] * z_3[p2_1];
            p2_1 = p2_1 + int(1);
            s_17 = s_19;
        }
        uint _S1256 = uint(i3_0);
        z_3[i3_0] = s_17 / l_2[tri_0(_S1256, _S1256)];
        i3_0 = i3_0 - int(1);
    }
    uint _S1257 = st_d_0(k_46, state_3);
    float4 _S1258 = float4(*(kernelContext_164->lp_0+_S1257)) ;
    thread float4 d0_0 = _S1258;
    uint _S1259 = _S1257 + 1U;
    float4 _S1260 = float4(*(kernelContext_164->lp_0+_S1259)) ;
    thread float4 d1_0 = _S1260;
    float3 _S1261 = float3(c1_1) ;
    float3 _S1262 = float3(c2_1) ;
    d0_0.xyz = _S1261 * _S1258.xyz + _S1262 * float3(z_3[int(0)], z_3[int(1)], z_3[int(2)]);
    d1_0.xyz = _S1261 * _S1260.xyz + _S1262 * float3(z_3[int(3)], z_3[int(4)], z_3[int(5)]);
    *(kernelContext_164->lp_0+_S1257) = packed_float4(d0_0) ;
    *(kernelContext_164->lp_0+_S1259) = packed_float4(d1_0) ;
    uint _S1263 = st_x_0(k_46, state_3, to_1);
    *(kernelContext_164->lp_0+_S1263) = packed_float4(float4(_S1226.xyz + d0_0.xyz, 0.0f)) ;
    *(kernelContext_164->lp_0+(_S1263 + 1U)) = packed_float4(float4(_S1227.xyz + d1_0.xyz, 0.0f)) ;
    return;
}

void lp_sweep_0(uint k_47, uint from_2, KernelContext_0 thread* kernelContext_165)
{
    st_sweep_0(k_47, 0U, from_2, kernelContext_165->params_0->lp_c1_0, kernelContext_165->params_0->lp_c2_0, kernelContext_165);
    return;
}

[[kernel]] void fr_lp_sweep_even(uint3 id_39 [[thread_position_in_grid]], FractureParams_0 constant* params_42 [[buffer(0)]], atomic<uint> device* atom_42 [[buffer(5)]], uint device* work_42 [[buffer(4)]], uint device* sort_42 [[buffer(11)]], packed_float4 device* loads_42 [[buffer(12)]], packed_float4 device* frames_42 [[buffer(6)]], packed_float4 device* bodies_42 [[buffer(7)]], packed_float4 device* chunks_42 [[buffer(1)]], Record_natural_0 device* manifolds_42 [[buffer(10)]], packed_uint4 device* bonds_42 [[buffer(2)]], uint device* args_42 [[buffer(13)]], uint device* info_42 [[buffer(15)]], ScanParams_0 constant* scan_42 [[buffer(14)]], packed_float4 device* parts_42 [[buffer(3)]], packed_float4 device* colliders_42 [[buffer(8)]], packed_uint4 device* collider_info_42 [[buffer(9)]], packed_float4 device* view_chunks_42 [[buffer(17)]], ViewParams_0 constant* view_42 [[buffer(16)]], packed_float4 device* objects_42 [[buffer(18)]], uint device* shot_bodies_42 [[buffer(20)]], float device* lines_42 [[buffer(19)]], packed_float4 device* geometry_42 [[buffer(21)]], packed_float4 device* shots_42 [[buffer(22)]], packed_float4 device* lp_42 [[buffer(24)]], packed_float4 device* ext_45 [[buffer(23)]], packed_float4 device* engine_contacts_42 [[buffer(25)]], CrushParams_0 constant* crush_42 [[buffer(28)]], packed_float4 device* crush_rw_42 [[buffer(27)]], packed_float4 device* crush_tab_42 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_166;
    (&kernelContext_166)->params_0 = params_42;
    (&kernelContext_166)->atom_0 = atom_42;
    (&kernelContext_166)->work_0 = work_42;
    (&kernelContext_166)->sort_0 = sort_42;
    (&kernelContext_166)->loads_0 = loads_42;
    (&kernelContext_166)->frames_0 = frames_42;
    (&kernelContext_166)->bodies_0 = bodies_42;
    (&kernelContext_166)->chunks_0 = chunks_42;
    (&kernelContext_166)->manifolds_0 = manifolds_42;
    (&kernelContext_166)->bonds_0 = bonds_42;
    (&kernelContext_166)->args_0 = args_42;
    (&kernelContext_166)->info_0 = info_42;
    (&kernelContext_166)->scan_0 = scan_42;
    (&kernelContext_166)->parts_0 = parts_42;
    (&kernelContext_166)->colliders_0 = colliders_42;
    (&kernelContext_166)->collider_info_0 = collider_info_42;
    (&kernelContext_166)->view_chunks_0 = view_chunks_42;
    (&kernelContext_166)->view_0 = view_42;
    (&kernelContext_166)->objects_0 = objects_42;
    (&kernelContext_166)->shot_bodies_0 = shot_bodies_42;
    (&kernelContext_166)->lines_0 = lines_42;
    (&kernelContext_166)->geometry_0 = geometry_42;
    (&kernelContext_166)->shots_0 = shots_42;
    (&kernelContext_166)->lp_0 = lp_42;
    (&kernelContext_166)->ext_0 = ext_45;
    (&kernelContext_166)->engine_contacts_0 = engine_contacts_42;
    (&kernelContext_166)->crush_0 = crush_42;
    (&kernelContext_166)->crush_rw_0 = crush_rw_42;
    (&kernelContext_166)->crush_tab_0 = crush_tab_42;
    threadgroup array<uint, int(1024)> g_scan_42;
    (&kernelContext_166)->g_scan_0 = &g_scan_42;
    threadgroup array<float, int(64)> g_il_best_42;
    (&kernelContext_166)->g_il_best_0 = &g_il_best_42;
    threadgroup array<float, int(256)> g_gi_x_42;
    (&kernelContext_166)->g_gi_x_0 = &g_gi_x_42;
    threadgroup array<float, int(256)> g_gi_m_42;
    (&kernelContext_166)->g_gi_m_0 = &g_gi_m_42;
    threadgroup array<uint, int(1280)> g_gi_lo_42;
    (&kernelContext_166)->g_gi_lo_0 = &g_gi_lo_42;
    threadgroup array<uint, int(1280)> g_gi_hi_42;
    (&kernelContext_166)->g_gi_hi_0 = &g_gi_hi_42;
    uint _S1264 = id_39.x;
    if(_S1264 < (params_42->chunk_count_0))
    {
        lp_sweep_0(_S1264, 0U, &kernelContext_166);
    }
    return;
}

[[kernel]] void fr_lp_sweep_odd(uint3 id_40 [[thread_position_in_grid]], FractureParams_0 constant* params_43 [[buffer(0)]], atomic<uint> device* atom_43 [[buffer(5)]], uint device* work_43 [[buffer(4)]], uint device* sort_43 [[buffer(11)]], packed_float4 device* loads_43 [[buffer(12)]], packed_float4 device* frames_43 [[buffer(6)]], packed_float4 device* bodies_43 [[buffer(7)]], packed_float4 device* chunks_43 [[buffer(1)]], Record_natural_0 device* manifolds_43 [[buffer(10)]], packed_uint4 device* bonds_43 [[buffer(2)]], uint device* args_43 [[buffer(13)]], uint device* info_43 [[buffer(15)]], ScanParams_0 constant* scan_43 [[buffer(14)]], packed_float4 device* parts_43 [[buffer(3)]], packed_float4 device* colliders_43 [[buffer(8)]], packed_uint4 device* collider_info_43 [[buffer(9)]], packed_float4 device* view_chunks_43 [[buffer(17)]], ViewParams_0 constant* view_43 [[buffer(16)]], packed_float4 device* objects_43 [[buffer(18)]], uint device* shot_bodies_43 [[buffer(20)]], float device* lines_43 [[buffer(19)]], packed_float4 device* geometry_43 [[buffer(21)]], packed_float4 device* shots_43 [[buffer(22)]], packed_float4 device* lp_43 [[buffer(24)]], packed_float4 device* ext_46 [[buffer(23)]], packed_float4 device* engine_contacts_43 [[buffer(25)]], CrushParams_0 constant* crush_43 [[buffer(28)]], packed_float4 device* crush_rw_43 [[buffer(27)]], packed_float4 device* crush_tab_43 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_167;
    (&kernelContext_167)->params_0 = params_43;
    (&kernelContext_167)->atom_0 = atom_43;
    (&kernelContext_167)->work_0 = work_43;
    (&kernelContext_167)->sort_0 = sort_43;
    (&kernelContext_167)->loads_0 = loads_43;
    (&kernelContext_167)->frames_0 = frames_43;
    (&kernelContext_167)->bodies_0 = bodies_43;
    (&kernelContext_167)->chunks_0 = chunks_43;
    (&kernelContext_167)->manifolds_0 = manifolds_43;
    (&kernelContext_167)->bonds_0 = bonds_43;
    (&kernelContext_167)->args_0 = args_43;
    (&kernelContext_167)->info_0 = info_43;
    (&kernelContext_167)->scan_0 = scan_43;
    (&kernelContext_167)->parts_0 = parts_43;
    (&kernelContext_167)->colliders_0 = colliders_43;
    (&kernelContext_167)->collider_info_0 = collider_info_43;
    (&kernelContext_167)->view_chunks_0 = view_chunks_43;
    (&kernelContext_167)->view_0 = view_43;
    (&kernelContext_167)->objects_0 = objects_43;
    (&kernelContext_167)->shot_bodies_0 = shot_bodies_43;
    (&kernelContext_167)->lines_0 = lines_43;
    (&kernelContext_167)->geometry_0 = geometry_43;
    (&kernelContext_167)->shots_0 = shots_43;
    (&kernelContext_167)->lp_0 = lp_43;
    (&kernelContext_167)->ext_0 = ext_46;
    (&kernelContext_167)->engine_contacts_0 = engine_contacts_43;
    (&kernelContext_167)->crush_0 = crush_43;
    (&kernelContext_167)->crush_rw_0 = crush_rw_43;
    (&kernelContext_167)->crush_tab_0 = crush_tab_43;
    threadgroup array<uint, int(1024)> g_scan_43;
    (&kernelContext_167)->g_scan_0 = &g_scan_43;
    threadgroup array<float, int(64)> g_il_best_43;
    (&kernelContext_167)->g_il_best_0 = &g_il_best_43;
    threadgroup array<float, int(256)> g_gi_x_43;
    (&kernelContext_167)->g_gi_x_0 = &g_gi_x_43;
    threadgroup array<float, int(256)> g_gi_m_43;
    (&kernelContext_167)->g_gi_m_0 = &g_gi_m_43;
    threadgroup array<uint, int(1280)> g_gi_lo_43;
    (&kernelContext_167)->g_gi_lo_0 = &g_gi_lo_43;
    threadgroup array<uint, int(1280)> g_gi_hi_43;
    (&kernelContext_167)->g_gi_hi_0 = &g_gi_hi_43;
    uint _S1265 = id_40.x;
    if(_S1265 < (params_43->chunk_count_0))
    {
        lp_sweep_0(_S1265, 1U, &kernelContext_167);
    }
    return;
}

void st_force_0(const LpBond_0 thread* b_48, uint ka_1, uint kb_1, uint state_4, uint c_24, float3 thread* q_lin_0, float3 thread* q_ang_0, KernelContext_0 thread* kernelContext_168)
{
    uint _S1266 = st_x_0(ka_1, state_4, c_24);
    uint _S1267 = st_x_0(kb_1, state_4, c_24);
    float3 _S1268 = (float4(*(kernelContext_168->lp_0+(_S1267 + 1U))) ).xyz;
    float3 _S1269 = (float4(*(kernelContext_168->lp_0+(_S1266 + 1U))) ).xyz;
    float3 delta_1 = (float4(*(kernelContext_168->lp_0+_S1267)) ).xyz + cross(_S1268, b_48->centroid_0 - (float4(*(kernelContext_168->chunks_0+4U * kb_1)) ).xyz) - ((float4(*(kernelContext_168->lp_0+_S1266)) ).xyz + cross(_S1269, b_48->centroid_0 - (float4(*(kernelContext_168->chunks_0+4U * ka_1)) ).xyz));
    float3 phi_1 = _S1268 - _S1269;
    float4 _S1270 = (&b_48->law_0)->stiff0_0;
    float kt_0 = (&b_48->law_0)->stiff1_0.x;
    float _S1271 = (&b_48->law_0)->stiff0_0.y;
    float3 _S1272 = b_48->t1_2;
    float3 _S1273 = b_48->t2_0;
    float3 _S1274 = b_48->n_6;
    *q_lin_0 = float3(_S1271 * dot(delta_1, b_48->t1_2), _S1271 * dot(delta_1, b_48->t2_0), (&b_48->law_0)->stiff0_0.x * dot(delta_1, b_48->n_6));
    *q_ang_0 = float3(_S1270.z * dot(phi_1, _S1272), _S1270.w * dot(phi_1, _S1273), kt_0 * dot(phi_1, _S1274));
    return;
}

void st_force_1(const LpBond_0 thread* b_49, uint ka_2, uint kb_2, uint state_5, uint c_25, float3 thread* q_lin_1, float3 thread* q_ang_1, KernelContext_0 thread* kernelContext_169)
{
    uint _S1275 = st_x_0(ka_2, state_5, c_25);
    uint _S1276 = st_x_0(kb_2, state_5, c_25);
    float3 _S1277 = (float4(*(kernelContext_169->lp_0+(_S1276 + 1U))) ).xyz;
    float3 _S1278 = (float4(*(kernelContext_169->lp_0+(_S1275 + 1U))) ).xyz;
    float3 delta_2 = (float4(*(kernelContext_169->lp_0+_S1276)) ).xyz + cross(_S1277, b_49->centroid_0 - (float4(*(kernelContext_169->chunks_0+4U * kb_2)) ).xyz) - ((float4(*(kernelContext_169->lp_0+_S1275)) ).xyz + cross(_S1278, b_49->centroid_0 - (float4(*(kernelContext_169->chunks_0+4U * ka_2)) ).xyz));
    float3 phi_2 = _S1277 - _S1278;
    float4 _S1279 = (&b_49->law_0)->stiff0_0;
    float kt_1 = (&b_49->law_0)->stiff1_0.x;
    float _S1280 = (&b_49->law_0)->stiff0_0.y;
    float3 _S1281 = b_49->t1_2;
    float3 _S1282 = b_49->t2_0;
    float3 _S1283 = b_49->n_6;
    *q_lin_1 = float3(_S1280 * dot(delta_2, b_49->t1_2), _S1280 * dot(delta_2, b_49->t2_0), (&b_49->law_0)->stiff0_0.x * dot(delta_2, b_49->n_6));
    *q_ang_1 = float3(_S1279.z * dot(phi_2, _S1281), _S1279.w * dot(phi_2, _S1282), kt_1 * dot(phi_2, _S1283));
    return;
}

void lp_force_0(const LpBond_0 thread* b_50, uint ka_3, uint kb_3, uint c_26, float3 thread* q_lin_2, float3 thread* q_ang_2, KernelContext_0 thread* kernelContext_170)
{
    st_force_1(b_50, ka_3, kb_3, 0U, c_26, q_lin_2, q_ang_2, kernelContext_170);
    return;
}

struct Measures_0
{
    float tension_0;
    float shear_0;
    float normal_compression_0;
    float compression_0;
    float compressive_force_0;
};

Measures_0 stress_measures_0(const JointBond_0 thread* b_51, float3 q_lin_3, float3 q_ang_3)
{
    float area_0 = b_51->geom0_0.x;
    float _S1284 = q_lin_3.z;
    float axial_0 = (metal::fast::divide((_S1284), (area_0)));
    float _S1285 = (metal::fast::divide((abs(q_ang_3.x)), (b_51->geom1_0.x)));
    float _S1286 = (metal::fast::divide((abs(q_ang_3.y)), (b_51->geom1_0.y)));
    float bending_0 = _S1285 + _S1286;
    float _S1287 = q_lin_3.x;
    float _S1288 = q_lin_3.y;
    float _S1289 = (metal::fast::sqrt((_S1287 * _S1287 + _S1288 * _S1288)));
    float _S1290 = (metal::fast::divide((_S1289), (area_0)));
    float _S1291 = (metal::fast::divide((abs(q_ang_3.z)), (b_51->geom0_0.w)));
    float shear_1 = _S1290 + _S1291;
    thread Measures_0 m_3;
    (&m_3)->tension_0 = axial_0 + bending_0;
    (&m_3)->shear_0 = shear_1;
    float _S1292 = - axial_0;
    (&m_3)->normal_compression_0 = max(_S1292, 0.0f);
    (&m_3)->compression_0 = _S1292 + bending_0;
    (&m_3)->compressive_force_0 = max(- _S1284, 0.0f);
    return m_3;
}

JointMaterial_0 lp_material_0(uint m_4, KernelContext_0 thread* kernelContext_171)
{
    uint o_9 = kernelContext_171->params_0->ext_mat_0 + 5U * m_4;
    thread JointMaterial_0 j_10;
    (&j_10)->strength_0 = float4(*(kernelContext_171->ext_0+o_9)) ;
    (&j_10)->energy_0 = float4(*(kernelContext_171->ext_0+(o_9 + 1U))) ;
    (&j_10)->dif_0 = float4(*(kernelContext_171->ext_0+(o_9 + 2U))) ;
    (&j_10)->misc_0 = float4(*(kernelContext_171->ext_0+(o_9 + 3U))) ;
    (&j_10)->kind_flags_0 = (as_type<uint4>((float4(*(kernelContext_171->ext_0+(o_9 + 4U))) )));
    return j_10;
}

float infinity_0()
{
    return float_bits_0(2139095040U);
}

float4 failure_indices_0(const JointMaterial_0 thread* mat_1, const JointBond_0 thread* b_52, const Measures_0 thread* m_5, float multiplier_0)
{
    float fc_2 = mat_1->strength_0.y * multiplier_0;
    float _S1293 = min(mat_1->strength_0.z * multiplier_0 + mat_1->strength_0.w * m_5->normal_compression_0, mat_1->energy_0.x * multiplier_0);
    thread float4 idx_0;
    float _S1294 = (metal::fast::divide((m_5->tension_0), (mat_1->strength_0.x * multiplier_0)));
    idx_0.x = max(_S1294, 0.0f);
    float _S1295;
    if(_S1293 > 0.0f)
    {
        float _S1296 = (metal::fast::divide((m_5->shear_0), (_S1293)));
        _S1295 = _S1296;
    }
    else
    {
        _S1295 = infinity_0();
    }
    idx_0.y = _S1295;
    float _S1297 = (metal::fast::divide((m_5->compression_0), (fc_2)));
    idx_0.z = max(_S1297, 0.0f);
    float _S1298 = b_52->stiff1_0.y;
    if(_S1298 > 0.0f)
    {
        float _S1299 = (metal::fast::divide((m_5->compressive_force_0), (_S1298)));
        _S1295 = _S1299;
    }
    else
    {
        _S1295 = 0.0f;
    }
    idx_0.w = _S1295;
    return idx_0;
}

[[kernel]] void fr_lp_breaks(uint3 id_41 [[thread_position_in_grid]], FractureParams_0 constant* params_44 [[buffer(0)]], atomic<uint> device* atom_44 [[buffer(5)]], uint device* work_44 [[buffer(4)]], uint device* sort_44 [[buffer(11)]], packed_float4 device* loads_44 [[buffer(12)]], packed_float4 device* frames_44 [[buffer(6)]], packed_float4 device* bodies_44 [[buffer(7)]], packed_float4 device* chunks_44 [[buffer(1)]], Record_natural_0 device* manifolds_44 [[buffer(10)]], packed_uint4 device* bonds_44 [[buffer(2)]], uint device* args_44 [[buffer(13)]], uint device* info_44 [[buffer(15)]], ScanParams_0 constant* scan_44 [[buffer(14)]], packed_float4 device* parts_44 [[buffer(3)]], packed_float4 device* colliders_44 [[buffer(8)]], packed_uint4 device* collider_info_44 [[buffer(9)]], packed_float4 device* view_chunks_44 [[buffer(17)]], ViewParams_0 constant* view_44 [[buffer(16)]], packed_float4 device* objects_44 [[buffer(18)]], uint device* shot_bodies_44 [[buffer(20)]], float device* lines_44 [[buffer(19)]], packed_float4 device* geometry_44 [[buffer(21)]], packed_float4 device* shots_44 [[buffer(22)]], packed_float4 device* lp_44 [[buffer(24)]], packed_float4 device* ext_47 [[buffer(23)]], packed_float4 device* engine_contacts_44 [[buffer(25)]], CrushParams_0 constant* crush_44 [[buffer(28)]], packed_float4 device* crush_rw_44 [[buffer(27)]], packed_float4 device* crush_tab_44 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_172;
    (&kernelContext_172)->params_0 = params_44;
    (&kernelContext_172)->atom_0 = atom_44;
    (&kernelContext_172)->work_0 = work_44;
    (&kernelContext_172)->sort_0 = sort_44;
    (&kernelContext_172)->loads_0 = loads_44;
    (&kernelContext_172)->frames_0 = frames_44;
    (&kernelContext_172)->bodies_0 = bodies_44;
    (&kernelContext_172)->chunks_0 = chunks_44;
    (&kernelContext_172)->manifolds_0 = manifolds_44;
    (&kernelContext_172)->bonds_0 = bonds_44;
    (&kernelContext_172)->args_0 = args_44;
    (&kernelContext_172)->info_0 = info_44;
    (&kernelContext_172)->scan_0 = scan_44;
    (&kernelContext_172)->parts_0 = parts_44;
    (&kernelContext_172)->colliders_0 = colliders_44;
    (&kernelContext_172)->collider_info_0 = collider_info_44;
    (&kernelContext_172)->view_chunks_0 = view_chunks_44;
    (&kernelContext_172)->view_0 = view_44;
    (&kernelContext_172)->objects_0 = objects_44;
    (&kernelContext_172)->shot_bodies_0 = shot_bodies_44;
    (&kernelContext_172)->lines_0 = lines_44;
    (&kernelContext_172)->geometry_0 = geometry_44;
    (&kernelContext_172)->shots_0 = shots_44;
    (&kernelContext_172)->lp_0 = lp_44;
    (&kernelContext_172)->ext_0 = ext_47;
    (&kernelContext_172)->engine_contacts_0 = engine_contacts_44;
    (&kernelContext_172)->crush_0 = crush_44;
    (&kernelContext_172)->crush_rw_0 = crush_rw_44;
    (&kernelContext_172)->crush_tab_0 = crush_tab_44;
    threadgroup array<uint, int(1024)> g_scan_44;
    (&kernelContext_172)->g_scan_0 = &g_scan_44;
    threadgroup array<float, int(64)> g_il_best_44;
    (&kernelContext_172)->g_il_best_0 = &g_il_best_44;
    threadgroup array<float, int(256)> g_gi_x_44;
    (&kernelContext_172)->g_gi_x_0 = &g_gi_x_44;
    threadgroup array<float, int(256)> g_gi_m_44;
    (&kernelContext_172)->g_gi_m_0 = &g_gi_m_44;
    threadgroup array<uint, int(1280)> g_gi_lo_44;
    (&kernelContext_172)->g_gi_lo_0 = &g_gi_lo_44;
    threadgroup array<uint, int(1280)> g_gi_hi_44;
    (&kernelContext_172)->g_gi_hi_0 = &g_gi_hi_44;
    uint i_22 = id_41.x;
    bool _S1300;
    if(i_22 >= (params_44->bond_count_0))
    {
        _S1300 = true;
    }
    else
    {
        uint _S1301 = w_alive_0(&kernelContext_172);
        _S1300 = (*((&kernelContext_172)->work_0+(_S1301 + i_22))) == 0U;
    }
    if(_S1300)
    {
        return;
    }
    uint4 _S1302 = uint4(*((&kernelContext_172)->bonds_0+i_22)) ;
    LpBond_0 _S1303 = lp_bond_0(i_22, &kernelContext_172);
    uint _S1304 = _S1302.x;
    uint _S1305 = _S1302.y;
    thread LpBond_0 _S1306 = _S1303;
    thread float3 q_lin_4;
    thread float3 q_ang_4;
    lp_force_0(&_S1306, _S1304, _S1305, 0U, &q_lin_4, &q_ang_4, &kernelContext_172);
    thread JointBond_0 _S1307 = _S1303.law_0;
    Measures_0 _S1308 = stress_measures_0(&_S1307, q_lin_4, q_ang_4);
    JointMaterial_0 _S1309 = lp_material_0(_S1303.law_0.ids_3.x, &kernelContext_172);
    float _S1310 = _S1303.law_0.geom1_0.w;
    thread JointMaterial_0 _S1311 = _S1309;
    thread JointBond_0 _S1312 = _S1303.law_0;
    thread Measures_0 _S1313 = _S1308;
    float4 _S1314 = failure_indices_0(&_S1311, &_S1312, &_S1313, _S1310);
    float _S1315 = max(max(_S1314.x, _S1314.y), max(_S1314.z, _S1314.w));
    uint _S1316 = a_counters_1(&kernelContext_172);
    uint _S1317 = atomic_fetch_max_explicit((&kernelContext_172)->atom_0+(_S1316 + 15U), (as_type<uint>((max(_S1315, 0.0f)))), memory_order_relaxed);
    if(_S1315 >= 1.0f)
    {
        uint _S1318 = w_alive_0(&kernelContext_172);
        *((&kernelContext_172)->work_0+(_S1318 + i_22)) = 0U;
        uint _S1319 = a_dirty_0(&kernelContext_172);
        uint _S1320 = body_of_0(_S1304, &kernelContext_172);
        uint _S1321 = atomic_fetch_or_explicit((&kernelContext_172)->atom_0+(_S1319 + _S1320), 1U, memory_order_relaxed);
        uint _S1322 = atomic_fetch_add_explicit((&kernelContext_172)->atom_0+_S1316, 1U, memory_order_relaxed);
        uint _S1323 = atomic_fetch_add_explicit((&kernelContext_172)->atom_0+(_S1316 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_22, &kernelContext_172);
    }
    return;
}

uint lp_view_0(uint k_48, KernelContext_0 thread* kernelContext_173)
{
    return 22U * kernelContext_173->params_0->chunk_count_0 + 7U * kernelContext_173->params_0->body_count_0 + k_48;
}

[[kernel]] void fr_lp_view(uint3 id_42 [[thread_position_in_grid]], FractureParams_0 constant* params_45 [[buffer(0)]], atomic<uint> device* atom_45 [[buffer(5)]], uint device* work_45 [[buffer(4)]], uint device* sort_45 [[buffer(11)]], packed_float4 device* loads_45 [[buffer(12)]], packed_float4 device* frames_45 [[buffer(6)]], packed_float4 device* bodies_45 [[buffer(7)]], packed_float4 device* chunks_45 [[buffer(1)]], Record_natural_0 device* manifolds_45 [[buffer(10)]], packed_uint4 device* bonds_45 [[buffer(2)]], uint device* args_45 [[buffer(13)]], uint device* info_45 [[buffer(15)]], ScanParams_0 constant* scan_45 [[buffer(14)]], packed_float4 device* parts_45 [[buffer(3)]], packed_float4 device* colliders_45 [[buffer(8)]], packed_uint4 device* collider_info_45 [[buffer(9)]], packed_float4 device* view_chunks_45 [[buffer(17)]], ViewParams_0 constant* view_45 [[buffer(16)]], packed_float4 device* objects_45 [[buffer(18)]], uint device* shot_bodies_45 [[buffer(20)]], float device* lines_45 [[buffer(19)]], packed_float4 device* geometry_45 [[buffer(21)]], packed_float4 device* shots_45 [[buffer(22)]], packed_float4 device* lp_45 [[buffer(24)]], packed_float4 device* ext_48 [[buffer(23)]], packed_float4 device* engine_contacts_45 [[buffer(25)]], CrushParams_0 constant* crush_45 [[buffer(28)]], packed_float4 device* crush_rw_45 [[buffer(27)]], packed_float4 device* crush_tab_45 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_174;
    (&kernelContext_174)->params_0 = params_45;
    (&kernelContext_174)->atom_0 = atom_45;
    (&kernelContext_174)->work_0 = work_45;
    (&kernelContext_174)->sort_0 = sort_45;
    (&kernelContext_174)->loads_0 = loads_45;
    (&kernelContext_174)->frames_0 = frames_45;
    (&kernelContext_174)->bodies_0 = bodies_45;
    (&kernelContext_174)->chunks_0 = chunks_45;
    (&kernelContext_174)->manifolds_0 = manifolds_45;
    (&kernelContext_174)->bonds_0 = bonds_45;
    (&kernelContext_174)->args_0 = args_45;
    (&kernelContext_174)->info_0 = info_45;
    (&kernelContext_174)->scan_0 = scan_45;
    (&kernelContext_174)->parts_0 = parts_45;
    (&kernelContext_174)->colliders_0 = colliders_45;
    (&kernelContext_174)->collider_info_0 = collider_info_45;
    (&kernelContext_174)->view_chunks_0 = view_chunks_45;
    (&kernelContext_174)->view_0 = view_45;
    (&kernelContext_174)->objects_0 = objects_45;
    (&kernelContext_174)->shot_bodies_0 = shot_bodies_45;
    (&kernelContext_174)->lines_0 = lines_45;
    (&kernelContext_174)->geometry_0 = geometry_45;
    (&kernelContext_174)->shots_0 = shots_45;
    (&kernelContext_174)->lp_0 = lp_45;
    (&kernelContext_174)->ext_0 = ext_48;
    (&kernelContext_174)->engine_contacts_0 = engine_contacts_45;
    (&kernelContext_174)->crush_0 = crush_45;
    (&kernelContext_174)->crush_rw_0 = crush_rw_45;
    (&kernelContext_174)->crush_tab_0 = crush_tab_45;
    threadgroup array<uint, int(1024)> g_scan_45;
    (&kernelContext_174)->g_scan_0 = &g_scan_45;
    threadgroup array<float, int(64)> g_il_best_45;
    (&kernelContext_174)->g_il_best_0 = &g_il_best_45;
    threadgroup array<float, int(256)> g_gi_x_45;
    (&kernelContext_174)->g_gi_x_0 = &g_gi_x_45;
    threadgroup array<float, int(256)> g_gi_m_45;
    (&kernelContext_174)->g_gi_m_0 = &g_gi_m_45;
    threadgroup array<uint, int(1280)> g_gi_lo_45;
    (&kernelContext_174)->g_gi_lo_0 = &g_gi_lo_45;
    threadgroup array<uint, int(1280)> g_gi_hi_45;
    (&kernelContext_174)->g_gi_hi_0 = &g_gi_hi_45;
    uint k_49 = id_42.x;
    if(k_49 >= (params_45->chunk_count_0))
    {
        return;
    }
    float4 _S1324 = float4(*((&kernelContext_174)->ext_0+((&kernelContext_174)->params_0->ext_chunks_0 + 4U * k_49))) ;
    uint _S1325 = (as_type<uint>((_S1324.x)));
    uint _S1326 = (as_type<uint>((_S1324.y)));
    float4 worst_0 = float4(0.0f) ;
    uint e_7 = 0U;
    for(;;)
    {
        if(e_7 < _S1326)
        {
        }
        else
        {
            break;
        }
        float4 _S1327 = lp_side_0(5U * (_S1325 + e_7), &kernelContext_174);
        uint i_23 = (as_type<uint>((_S1327.w)));
        uint _S1328 = w_alive_0(&kernelContext_174);
        if((*((&kernelContext_174)->work_0+(_S1328 + i_23))) == 0U)
        {
            e_7 = e_7 + 1U;
            continue;
        }
        uint4 _S1329 = uint4(*((&kernelContext_174)->bonds_0+i_23)) ;
        LpBond_0 _S1330 = lp_bond_0(i_23, &kernelContext_174);
        uint _S1331 = _S1329.x;
        uint _S1332 = _S1329.y;
        thread LpBond_0 _S1333 = _S1330;
        thread float3 q_lin_5;
        thread float3 q_ang_5;
        lp_force_0(&_S1333, _S1331, _S1332, 0U, &q_lin_5, &q_ang_5, &kernelContext_174);
        thread JointBond_0 _S1334 = _S1330.law_0;
        Measures_0 _S1335 = stress_measures_0(&_S1334, q_lin_5, q_ang_5);
        JointMaterial_0 _S1336 = lp_material_0(_S1330.law_0.ids_3.x, &kernelContext_174);
        float _S1337 = _S1330.law_0.geom1_0.w;
        thread JointMaterial_0 _S1338 = _S1336;
        thread JointBond_0 _S1339 = _S1330.law_0;
        thread Measures_0 _S1340 = _S1335;
        float4 _S1341 = failure_indices_0(&_S1338, &_S1339, &_S1340, _S1337);
        worst_0 = max(worst_0, _S1341);
        e_7 = e_7 + 1U;
    }
    uint _S1342 = lp_view_0(k_49, &kernelContext_174);
    *((&kernelContext_174)->lp_0+_S1342) = packed_float4(worst_0) ;
    return;
}

[[kernel]] void fr_il_first_reset(uint3 id_43 [[thread_position_in_grid]], FractureParams_0 constant* params_46 [[buffer(0)]], atomic<uint> device* atom_46 [[buffer(5)]], uint device* work_46 [[buffer(4)]], uint device* sort_46 [[buffer(11)]], packed_float4 device* loads_46 [[buffer(12)]], packed_float4 device* frames_46 [[buffer(6)]], packed_float4 device* bodies_46 [[buffer(7)]], packed_float4 device* chunks_46 [[buffer(1)]], Record_natural_0 device* manifolds_46 [[buffer(10)]], packed_uint4 device* bonds_46 [[buffer(2)]], uint device* args_46 [[buffer(13)]], uint device* info_46 [[buffer(15)]], ScanParams_0 constant* scan_46 [[buffer(14)]], packed_float4 device* parts_46 [[buffer(3)]], packed_float4 device* colliders_46 [[buffer(8)]], packed_uint4 device* collider_info_46 [[buffer(9)]], packed_float4 device* view_chunks_46 [[buffer(17)]], ViewParams_0 constant* view_46 [[buffer(16)]], packed_float4 device* objects_46 [[buffer(18)]], uint device* shot_bodies_46 [[buffer(20)]], float device* lines_46 [[buffer(19)]], packed_float4 device* geometry_46 [[buffer(21)]], packed_float4 device* shots_46 [[buffer(22)]], packed_float4 device* lp_46 [[buffer(24)]], packed_float4 device* ext_49 [[buffer(23)]], packed_float4 device* engine_contacts_46 [[buffer(25)]], CrushParams_0 constant* crush_46 [[buffer(28)]], packed_float4 device* crush_rw_46 [[buffer(27)]], packed_float4 device* crush_tab_46 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_175;
    (&kernelContext_175)->params_0 = params_46;
    (&kernelContext_175)->atom_0 = atom_46;
    (&kernelContext_175)->work_0 = work_46;
    (&kernelContext_175)->sort_0 = sort_46;
    (&kernelContext_175)->loads_0 = loads_46;
    (&kernelContext_175)->frames_0 = frames_46;
    (&kernelContext_175)->bodies_0 = bodies_46;
    (&kernelContext_175)->chunks_0 = chunks_46;
    (&kernelContext_175)->manifolds_0 = manifolds_46;
    (&kernelContext_175)->bonds_0 = bonds_46;
    (&kernelContext_175)->args_0 = args_46;
    (&kernelContext_175)->info_0 = info_46;
    (&kernelContext_175)->scan_0 = scan_46;
    (&kernelContext_175)->parts_0 = parts_46;
    (&kernelContext_175)->colliders_0 = colliders_46;
    (&kernelContext_175)->collider_info_0 = collider_info_46;
    (&kernelContext_175)->view_chunks_0 = view_chunks_46;
    (&kernelContext_175)->view_0 = view_46;
    (&kernelContext_175)->objects_0 = objects_46;
    (&kernelContext_175)->shot_bodies_0 = shot_bodies_46;
    (&kernelContext_175)->lines_0 = lines_46;
    (&kernelContext_175)->geometry_0 = geometry_46;
    (&kernelContext_175)->shots_0 = shots_46;
    (&kernelContext_175)->lp_0 = lp_46;
    (&kernelContext_175)->ext_0 = ext_49;
    (&kernelContext_175)->engine_contacts_0 = engine_contacts_46;
    (&kernelContext_175)->crush_0 = crush_46;
    (&kernelContext_175)->crush_rw_0 = crush_rw_46;
    (&kernelContext_175)->crush_tab_0 = crush_tab_46;
    threadgroup array<uint, int(1024)> g_scan_46;
    (&kernelContext_175)->g_scan_0 = &g_scan_46;
    threadgroup array<float, int(64)> g_il_best_46;
    (&kernelContext_175)->g_il_best_0 = &g_il_best_46;
    threadgroup array<float, int(256)> g_gi_x_46;
    (&kernelContext_175)->g_gi_x_0 = &g_gi_x_46;
    threadgroup array<float, int(256)> g_gi_m_46;
    (&kernelContext_175)->g_gi_m_0 = &g_gi_m_46;
    threadgroup array<uint, int(1280)> g_gi_lo_46;
    (&kernelContext_175)->g_gi_lo_0 = &g_gi_lo_46;
    threadgroup array<uint, int(1280)> g_gi_hi_46;
    (&kernelContext_175)->g_gi_hi_0 = &g_gi_hi_46;
    uint _S1343 = id_43.x;
    if(_S1343 == 0U)
    {
        uint _S1344 = a_il_cursor_1(&kernelContext_175);
        atomic_store_explicit((&kernelContext_175)->atom_0+_S1344, 0U, memory_order_relaxed);
    }
    if(_S1343 < ((&kernelContext_175)->params_0->shot_count_0))
    {
        uint _S1345 = a_first_1(_S1343, &kernelContext_175);
        atomic_store_explicit((&kernelContext_175)->atom_0+_S1345, 2139095040U, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_il_first(uint3 id_44 [[thread_position_in_grid]], FractureParams_0 constant* params_47 [[buffer(0)]], atomic<uint> device* atom_47 [[buffer(5)]], uint device* work_47 [[buffer(4)]], uint device* sort_47 [[buffer(11)]], packed_float4 device* loads_47 [[buffer(12)]], packed_float4 device* frames_47 [[buffer(6)]], packed_float4 device* bodies_47 [[buffer(7)]], packed_float4 device* chunks_47 [[buffer(1)]], Record_natural_0 device* manifolds_47 [[buffer(10)]], packed_uint4 device* bonds_47 [[buffer(2)]], uint device* args_47 [[buffer(13)]], uint device* info_47 [[buffer(15)]], ScanParams_0 constant* scan_47 [[buffer(14)]], packed_float4 device* parts_47 [[buffer(3)]], packed_float4 device* colliders_47 [[buffer(8)]], packed_uint4 device* collider_info_47 [[buffer(9)]], packed_float4 device* view_chunks_47 [[buffer(17)]], ViewParams_0 constant* view_47 [[buffer(16)]], packed_float4 device* objects_47 [[buffer(18)]], uint device* shot_bodies_47 [[buffer(20)]], float device* lines_47 [[buffer(19)]], packed_float4 device* geometry_47 [[buffer(21)]], packed_float4 device* shots_47 [[buffer(22)]], packed_float4 device* lp_47 [[buffer(24)]], packed_float4 device* ext_50 [[buffer(23)]], packed_float4 device* engine_contacts_47 [[buffer(25)]], CrushParams_0 constant* crush_47 [[buffer(28)]], packed_float4 device* crush_rw_47 [[buffer(27)]], packed_float4 device* crush_tab_47 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_176;
    (&kernelContext_176)->params_0 = params_47;
    (&kernelContext_176)->atom_0 = atom_47;
    (&kernelContext_176)->work_0 = work_47;
    (&kernelContext_176)->sort_0 = sort_47;
    (&kernelContext_176)->loads_0 = loads_47;
    (&kernelContext_176)->frames_0 = frames_47;
    (&kernelContext_176)->bodies_0 = bodies_47;
    (&kernelContext_176)->chunks_0 = chunks_47;
    (&kernelContext_176)->manifolds_0 = manifolds_47;
    (&kernelContext_176)->bonds_0 = bonds_47;
    (&kernelContext_176)->args_0 = args_47;
    (&kernelContext_176)->info_0 = info_47;
    (&kernelContext_176)->scan_0 = scan_47;
    (&kernelContext_176)->parts_0 = parts_47;
    (&kernelContext_176)->colliders_0 = colliders_47;
    (&kernelContext_176)->collider_info_0 = collider_info_47;
    (&kernelContext_176)->view_chunks_0 = view_chunks_47;
    (&kernelContext_176)->view_0 = view_47;
    (&kernelContext_176)->objects_0 = objects_47;
    (&kernelContext_176)->shot_bodies_0 = shot_bodies_47;
    (&kernelContext_176)->lines_0 = lines_47;
    (&kernelContext_176)->geometry_0 = geometry_47;
    (&kernelContext_176)->shots_0 = shots_47;
    (&kernelContext_176)->lp_0 = lp_47;
    (&kernelContext_176)->ext_0 = ext_50;
    (&kernelContext_176)->engine_contacts_0 = engine_contacts_47;
    (&kernelContext_176)->crush_0 = crush_47;
    (&kernelContext_176)->crush_rw_0 = crush_rw_47;
    (&kernelContext_176)->crush_tab_0 = crush_tab_47;
    threadgroup array<uint, int(1024)> g_scan_47;
    (&kernelContext_176)->g_scan_0 = &g_scan_47;
    threadgroup array<float, int(64)> g_il_best_47;
    (&kernelContext_176)->g_il_best_0 = &g_il_best_47;
    threadgroup array<float, int(256)> g_gi_x_47;
    (&kernelContext_176)->g_gi_x_0 = &g_gi_x_47;
    threadgroup array<float, int(256)> g_gi_m_47;
    (&kernelContext_176)->g_gi_m_0 = &g_gi_m_47;
    threadgroup array<uint, int(1280)> g_gi_lo_47;
    (&kernelContext_176)->g_gi_lo_0 = &g_gi_lo_47;
    threadgroup array<uint, int(1280)> g_gi_hi_47;
    (&kernelContext_176)->g_gi_hi_0 = &g_gi_hi_47;
    uint b_53 = id_44.x;
    bool _S1346;
    if(b_53 >= (params_47->body_count_0))
    {
        _S1346 = true;
    }
    else
    {
        _S1346 = ((&kernelContext_176)->params_0->shot_count_0) == 0U;
    }
    if(_S1346)
    {
        return;
    }
    thread uint shot_10;
    bool _S1347 = struck_0(b_53, &shot_10, &kernelContext_176);
    if(!_S1347)
    {
        return;
    }
    uint _S1348 = a_first_1(shot_10, &kernelContext_176);
    atomic<uint> device* _S1349 = (&kernelContext_176)->atom_0+_S1348;
    uint _S1350 = a_strike_0(&kernelContext_176);
    uint _S1351 = atomic_load_explicit((&kernelContext_176)->atom_0+(_S1350 + 9U * b_53 + 6U), memory_order_relaxed);
    uint _S1352 = atomic_fetch_min_explicit(_S1349, _S1351, memory_order_relaxed);
    return;
}

bool cs_struck_1(uint b_54, KernelContext_0 thread* kernelContext_177)
{
    bool _S1353;
    if(b_54 < (kernelContext_177->params_0->body_count_0))
    {
        uint _S1354 = a_cs_0(b_54, kernelContext_177);
        uint _S1355 = atomic_load_explicit(kernelContext_177->atom_0+(_S1354 + 1U), memory_order_relaxed);
        _S1353 = _S1355 != 0U;
    }
    else
    {
        _S1353 = false;
    }
    return _S1353;
}

[[kernel]] void fr_il_begin(uint3 id_45 [[thread_position_in_grid]], FractureParams_0 constant* params_48 [[buffer(0)]], atomic<uint> device* atom_48 [[buffer(5)]], uint device* work_48 [[buffer(4)]], uint device* sort_48 [[buffer(11)]], packed_float4 device* loads_48 [[buffer(12)]], packed_float4 device* frames_48 [[buffer(6)]], packed_float4 device* bodies_48 [[buffer(7)]], packed_float4 device* chunks_48 [[buffer(1)]], Record_natural_0 device* manifolds_48 [[buffer(10)]], packed_uint4 device* bonds_48 [[buffer(2)]], uint device* args_48 [[buffer(13)]], uint device* info_48 [[buffer(15)]], ScanParams_0 constant* scan_48 [[buffer(14)]], packed_float4 device* parts_48 [[buffer(3)]], packed_float4 device* colliders_48 [[buffer(8)]], packed_uint4 device* collider_info_48 [[buffer(9)]], packed_float4 device* view_chunks_48 [[buffer(17)]], ViewParams_0 constant* view_48 [[buffer(16)]], packed_float4 device* objects_48 [[buffer(18)]], uint device* shot_bodies_48 [[buffer(20)]], float device* lines_48 [[buffer(19)]], packed_float4 device* geometry_48 [[buffer(21)]], packed_float4 device* shots_48 [[buffer(22)]], packed_float4 device* lp_48 [[buffer(24)]], packed_float4 device* ext_51 [[buffer(23)]], packed_float4 device* engine_contacts_48 [[buffer(25)]], CrushParams_0 constant* crush_48 [[buffer(28)]], packed_float4 device* crush_rw_48 [[buffer(27)]], packed_float4 device* crush_tab_48 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_178;
    (&kernelContext_178)->params_0 = params_48;
    (&kernelContext_178)->atom_0 = atom_48;
    (&kernelContext_178)->work_0 = work_48;
    (&kernelContext_178)->sort_0 = sort_48;
    (&kernelContext_178)->loads_0 = loads_48;
    (&kernelContext_178)->frames_0 = frames_48;
    (&kernelContext_178)->bodies_0 = bodies_48;
    (&kernelContext_178)->chunks_0 = chunks_48;
    (&kernelContext_178)->manifolds_0 = manifolds_48;
    (&kernelContext_178)->bonds_0 = bonds_48;
    (&kernelContext_178)->args_0 = args_48;
    (&kernelContext_178)->info_0 = info_48;
    (&kernelContext_178)->scan_0 = scan_48;
    (&kernelContext_178)->parts_0 = parts_48;
    (&kernelContext_178)->colliders_0 = colliders_48;
    (&kernelContext_178)->collider_info_0 = collider_info_48;
    (&kernelContext_178)->view_chunks_0 = view_chunks_48;
    (&kernelContext_178)->view_0 = view_48;
    (&kernelContext_178)->objects_0 = objects_48;
    (&kernelContext_178)->shot_bodies_0 = shot_bodies_48;
    (&kernelContext_178)->lines_0 = lines_48;
    (&kernelContext_178)->geometry_0 = geometry_48;
    (&kernelContext_178)->shots_0 = shots_48;
    (&kernelContext_178)->lp_0 = lp_48;
    (&kernelContext_178)->ext_0 = ext_51;
    (&kernelContext_178)->engine_contacts_0 = engine_contacts_48;
    (&kernelContext_178)->crush_0 = crush_48;
    (&kernelContext_178)->crush_rw_0 = crush_rw_48;
    (&kernelContext_178)->crush_tab_0 = crush_tab_48;
    threadgroup array<uint, int(1024)> g_scan_48;
    (&kernelContext_178)->g_scan_0 = &g_scan_48;
    threadgroup array<float, int(64)> g_il_best_48;
    (&kernelContext_178)->g_il_best_0 = &g_il_best_48;
    threadgroup array<float, int(256)> g_gi_x_48;
    (&kernelContext_178)->g_gi_x_0 = &g_gi_x_48;
    threadgroup array<float, int(256)> g_gi_m_48;
    (&kernelContext_178)->g_gi_m_0 = &g_gi_m_48;
    threadgroup array<uint, int(1280)> g_gi_lo_48;
    (&kernelContext_178)->g_gi_lo_0 = &g_gi_lo_48;
    threadgroup array<uint, int(1280)> g_gi_hi_48;
    (&kernelContext_178)->g_gi_hi_0 = &g_gi_hi_48;
    if((params_48->shot_count_0) > 0U)
    {
        il_begin_1(id_45.x, &kernelContext_178);
    }
    return;
}

[[kernel]] void fr_il_tube_count(uint3 id_46 [[thread_position_in_grid]], FractureParams_0 constant* params_49 [[buffer(0)]], atomic<uint> device* atom_49 [[buffer(5)]], uint device* work_49 [[buffer(4)]], uint device* sort_49 [[buffer(11)]], packed_float4 device* loads_49 [[buffer(12)]], packed_float4 device* frames_49 [[buffer(6)]], packed_float4 device* bodies_49 [[buffer(7)]], packed_float4 device* chunks_49 [[buffer(1)]], Record_natural_0 device* manifolds_49 [[buffer(10)]], packed_uint4 device* bonds_49 [[buffer(2)]], uint device* args_49 [[buffer(13)]], uint device* info_49 [[buffer(15)]], ScanParams_0 constant* scan_49 [[buffer(14)]], packed_float4 device* parts_49 [[buffer(3)]], packed_float4 device* colliders_49 [[buffer(8)]], packed_uint4 device* collider_info_49 [[buffer(9)]], packed_float4 device* view_chunks_49 [[buffer(17)]], ViewParams_0 constant* view_49 [[buffer(16)]], packed_float4 device* objects_49 [[buffer(18)]], uint device* shot_bodies_49 [[buffer(20)]], float device* lines_49 [[buffer(19)]], packed_float4 device* geometry_49 [[buffer(21)]], packed_float4 device* shots_49 [[buffer(22)]], packed_float4 device* lp_49 [[buffer(24)]], packed_float4 device* ext_52 [[buffer(23)]], packed_float4 device* engine_contacts_49 [[buffer(25)]], CrushParams_0 constant* crush_49 [[buffer(28)]], packed_float4 device* crush_rw_49 [[buffer(27)]], packed_float4 device* crush_tab_49 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_179;
    (&kernelContext_179)->params_0 = params_49;
    (&kernelContext_179)->atom_0 = atom_49;
    (&kernelContext_179)->work_0 = work_49;
    (&kernelContext_179)->sort_0 = sort_49;
    (&kernelContext_179)->loads_0 = loads_49;
    (&kernelContext_179)->frames_0 = frames_49;
    (&kernelContext_179)->bodies_0 = bodies_49;
    (&kernelContext_179)->chunks_0 = chunks_49;
    (&kernelContext_179)->manifolds_0 = manifolds_49;
    (&kernelContext_179)->bonds_0 = bonds_49;
    (&kernelContext_179)->args_0 = args_49;
    (&kernelContext_179)->info_0 = info_49;
    (&kernelContext_179)->scan_0 = scan_49;
    (&kernelContext_179)->parts_0 = parts_49;
    (&kernelContext_179)->colliders_0 = colliders_49;
    (&kernelContext_179)->collider_info_0 = collider_info_49;
    (&kernelContext_179)->view_chunks_0 = view_chunks_49;
    (&kernelContext_179)->view_0 = view_49;
    (&kernelContext_179)->objects_0 = objects_49;
    (&kernelContext_179)->shot_bodies_0 = shot_bodies_49;
    (&kernelContext_179)->lines_0 = lines_49;
    (&kernelContext_179)->geometry_0 = geometry_49;
    (&kernelContext_179)->shots_0 = shots_49;
    (&kernelContext_179)->lp_0 = lp_49;
    (&kernelContext_179)->ext_0 = ext_52;
    (&kernelContext_179)->engine_contacts_0 = engine_contacts_49;
    (&kernelContext_179)->crush_0 = crush_49;
    (&kernelContext_179)->crush_rw_0 = crush_rw_49;
    (&kernelContext_179)->crush_tab_0 = crush_tab_49;
    threadgroup array<uint, int(1024)> g_scan_49;
    (&kernelContext_179)->g_scan_0 = &g_scan_49;
    threadgroup array<float, int(64)> g_il_best_49;
    (&kernelContext_179)->g_il_best_0 = &g_il_best_49;
    threadgroup array<float, int(256)> g_gi_x_49;
    (&kernelContext_179)->g_gi_x_0 = &g_gi_x_49;
    threadgroup array<float, int(256)> g_gi_m_49;
    (&kernelContext_179)->g_gi_m_0 = &g_gi_m_49;
    threadgroup array<uint, int(1280)> g_gi_lo_49;
    (&kernelContext_179)->g_gi_lo_0 = &g_gi_lo_49;
    threadgroup array<uint, int(1280)> g_gi_hi_49;
    (&kernelContext_179)->g_gi_hi_0 = &g_gi_hi_49;
    if((params_49->shot_count_0) > 0U)
    {
        il_tube_count_1(id_46.x, &kernelContext_179);
    }
    return;
}

[[kernel]] void fr_il_tube_base(uint3 id_47 [[thread_position_in_grid]], FractureParams_0 constant* params_50 [[buffer(0)]], atomic<uint> device* atom_50 [[buffer(5)]], uint device* work_50 [[buffer(4)]], uint device* sort_50 [[buffer(11)]], packed_float4 device* loads_50 [[buffer(12)]], packed_float4 device* frames_50 [[buffer(6)]], packed_float4 device* bodies_50 [[buffer(7)]], packed_float4 device* chunks_50 [[buffer(1)]], Record_natural_0 device* manifolds_50 [[buffer(10)]], packed_uint4 device* bonds_50 [[buffer(2)]], uint device* args_50 [[buffer(13)]], uint device* info_50 [[buffer(15)]], ScanParams_0 constant* scan_50 [[buffer(14)]], packed_float4 device* parts_50 [[buffer(3)]], packed_float4 device* colliders_50 [[buffer(8)]], packed_uint4 device* collider_info_50 [[buffer(9)]], packed_float4 device* view_chunks_50 [[buffer(17)]], ViewParams_0 constant* view_50 [[buffer(16)]], packed_float4 device* objects_50 [[buffer(18)]], uint device* shot_bodies_50 [[buffer(20)]], float device* lines_50 [[buffer(19)]], packed_float4 device* geometry_50 [[buffer(21)]], packed_float4 device* shots_50 [[buffer(22)]], packed_float4 device* lp_50 [[buffer(24)]], packed_float4 device* ext_53 [[buffer(23)]], packed_float4 device* engine_contacts_50 [[buffer(25)]], CrushParams_0 constant* crush_50 [[buffer(28)]], packed_float4 device* crush_rw_50 [[buffer(27)]], packed_float4 device* crush_tab_50 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_180;
    (&kernelContext_180)->params_0 = params_50;
    (&kernelContext_180)->atom_0 = atom_50;
    (&kernelContext_180)->work_0 = work_50;
    (&kernelContext_180)->sort_0 = sort_50;
    (&kernelContext_180)->loads_0 = loads_50;
    (&kernelContext_180)->frames_0 = frames_50;
    (&kernelContext_180)->bodies_0 = bodies_50;
    (&kernelContext_180)->chunks_0 = chunks_50;
    (&kernelContext_180)->manifolds_0 = manifolds_50;
    (&kernelContext_180)->bonds_0 = bonds_50;
    (&kernelContext_180)->args_0 = args_50;
    (&kernelContext_180)->info_0 = info_50;
    (&kernelContext_180)->scan_0 = scan_50;
    (&kernelContext_180)->parts_0 = parts_50;
    (&kernelContext_180)->colliders_0 = colliders_50;
    (&kernelContext_180)->collider_info_0 = collider_info_50;
    (&kernelContext_180)->view_chunks_0 = view_chunks_50;
    (&kernelContext_180)->view_0 = view_50;
    (&kernelContext_180)->objects_0 = objects_50;
    (&kernelContext_180)->shot_bodies_0 = shot_bodies_50;
    (&kernelContext_180)->lines_0 = lines_50;
    (&kernelContext_180)->geometry_0 = geometry_50;
    (&kernelContext_180)->shots_0 = shots_50;
    (&kernelContext_180)->lp_0 = lp_50;
    (&kernelContext_180)->ext_0 = ext_53;
    (&kernelContext_180)->engine_contacts_0 = engine_contacts_50;
    (&kernelContext_180)->crush_0 = crush_50;
    (&kernelContext_180)->crush_rw_0 = crush_rw_50;
    (&kernelContext_180)->crush_tab_0 = crush_tab_50;
    threadgroup array<uint, int(1024)> g_scan_50;
    (&kernelContext_180)->g_scan_0 = &g_scan_50;
    threadgroup array<float, int(64)> g_il_best_50;
    (&kernelContext_180)->g_il_best_0 = &g_il_best_50;
    threadgroup array<float, int(256)> g_gi_x_50;
    (&kernelContext_180)->g_gi_x_0 = &g_gi_x_50;
    threadgroup array<float, int(256)> g_gi_m_50;
    (&kernelContext_180)->g_gi_m_0 = &g_gi_m_50;
    threadgroup array<uint, int(1280)> g_gi_lo_50;
    (&kernelContext_180)->g_gi_lo_0 = &g_gi_lo_50;
    threadgroup array<uint, int(1280)> g_gi_hi_50;
    (&kernelContext_180)->g_gi_hi_0 = &g_gi_hi_50;
    if((params_50->shot_count_0) > 0U)
    {
        il_tube_base_1(id_47.x, &kernelContext_180);
    }
    return;
}

[[kernel]] void fr_il_tube_collect(uint3 id_48 [[thread_position_in_grid]], FractureParams_0 constant* params_51 [[buffer(0)]], atomic<uint> device* atom_51 [[buffer(5)]], uint device* work_51 [[buffer(4)]], uint device* sort_51 [[buffer(11)]], packed_float4 device* loads_51 [[buffer(12)]], packed_float4 device* frames_51 [[buffer(6)]], packed_float4 device* bodies_51 [[buffer(7)]], packed_float4 device* chunks_51 [[buffer(1)]], Record_natural_0 device* manifolds_51 [[buffer(10)]], packed_uint4 device* bonds_51 [[buffer(2)]], uint device* args_51 [[buffer(13)]], uint device* info_51 [[buffer(15)]], ScanParams_0 constant* scan_51 [[buffer(14)]], packed_float4 device* parts_51 [[buffer(3)]], packed_float4 device* colliders_51 [[buffer(8)]], packed_uint4 device* collider_info_51 [[buffer(9)]], packed_float4 device* view_chunks_51 [[buffer(17)]], ViewParams_0 constant* view_51 [[buffer(16)]], packed_float4 device* objects_51 [[buffer(18)]], uint device* shot_bodies_51 [[buffer(20)]], float device* lines_51 [[buffer(19)]], packed_float4 device* geometry_51 [[buffer(21)]], packed_float4 device* shots_51 [[buffer(22)]], packed_float4 device* lp_51 [[buffer(24)]], packed_float4 device* ext_54 [[buffer(23)]], packed_float4 device* engine_contacts_51 [[buffer(25)]], CrushParams_0 constant* crush_51 [[buffer(28)]], packed_float4 device* crush_rw_51 [[buffer(27)]], packed_float4 device* crush_tab_51 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_181;
    (&kernelContext_181)->params_0 = params_51;
    (&kernelContext_181)->atom_0 = atom_51;
    (&kernelContext_181)->work_0 = work_51;
    (&kernelContext_181)->sort_0 = sort_51;
    (&kernelContext_181)->loads_0 = loads_51;
    (&kernelContext_181)->frames_0 = frames_51;
    (&kernelContext_181)->bodies_0 = bodies_51;
    (&kernelContext_181)->chunks_0 = chunks_51;
    (&kernelContext_181)->manifolds_0 = manifolds_51;
    (&kernelContext_181)->bonds_0 = bonds_51;
    (&kernelContext_181)->args_0 = args_51;
    (&kernelContext_181)->info_0 = info_51;
    (&kernelContext_181)->scan_0 = scan_51;
    (&kernelContext_181)->parts_0 = parts_51;
    (&kernelContext_181)->colliders_0 = colliders_51;
    (&kernelContext_181)->collider_info_0 = collider_info_51;
    (&kernelContext_181)->view_chunks_0 = view_chunks_51;
    (&kernelContext_181)->view_0 = view_51;
    (&kernelContext_181)->objects_0 = objects_51;
    (&kernelContext_181)->shot_bodies_0 = shot_bodies_51;
    (&kernelContext_181)->lines_0 = lines_51;
    (&kernelContext_181)->geometry_0 = geometry_51;
    (&kernelContext_181)->shots_0 = shots_51;
    (&kernelContext_181)->lp_0 = lp_51;
    (&kernelContext_181)->ext_0 = ext_54;
    (&kernelContext_181)->engine_contacts_0 = engine_contacts_51;
    (&kernelContext_181)->crush_0 = crush_51;
    (&kernelContext_181)->crush_rw_0 = crush_rw_51;
    (&kernelContext_181)->crush_tab_0 = crush_tab_51;
    threadgroup array<uint, int(1024)> g_scan_51;
    (&kernelContext_181)->g_scan_0 = &g_scan_51;
    threadgroup array<float, int(64)> g_il_best_51;
    (&kernelContext_181)->g_il_best_0 = &g_il_best_51;
    threadgroup array<float, int(256)> g_gi_x_51;
    (&kernelContext_181)->g_gi_x_0 = &g_gi_x_51;
    threadgroup array<float, int(256)> g_gi_m_51;
    (&kernelContext_181)->g_gi_m_0 = &g_gi_m_51;
    threadgroup array<uint, int(1280)> g_gi_lo_51;
    (&kernelContext_181)->g_gi_lo_0 = &g_gi_lo_51;
    threadgroup array<uint, int(1280)> g_gi_hi_51;
    (&kernelContext_181)->g_gi_hi_0 = &g_gi_hi_51;
    if((params_51->shot_count_0) > 0U)
    {
        il_tube_collect_1(id_48.x, &kernelContext_181);
    }
    return;
}

[[kernel]] void fr_il_run(uint3 group_1 [[threadgroup_position_in_grid]], uint3 thread_4 [[thread_position_in_threadgroup]], FractureParams_0 constant* params_52 [[buffer(0)]], atomic<uint> device* atom_52 [[buffer(5)]], uint device* work_52 [[buffer(4)]], uint device* sort_52 [[buffer(11)]], packed_float4 device* loads_52 [[buffer(12)]], packed_float4 device* frames_52 [[buffer(6)]], packed_float4 device* bodies_52 [[buffer(7)]], packed_float4 device* chunks_52 [[buffer(1)]], Record_natural_0 device* manifolds_52 [[buffer(10)]], packed_uint4 device* bonds_52 [[buffer(2)]], uint device* args_52 [[buffer(13)]], uint device* info_52 [[buffer(15)]], ScanParams_0 constant* scan_52 [[buffer(14)]], packed_float4 device* parts_52 [[buffer(3)]], packed_float4 device* colliders_52 [[buffer(8)]], packed_uint4 device* collider_info_52 [[buffer(9)]], packed_float4 device* view_chunks_52 [[buffer(17)]], ViewParams_0 constant* view_52 [[buffer(16)]], packed_float4 device* objects_52 [[buffer(18)]], uint device* shot_bodies_52 [[buffer(20)]], float device* lines_52 [[buffer(19)]], packed_float4 device* geometry_52 [[buffer(21)]], packed_float4 device* shots_52 [[buffer(22)]], packed_float4 device* lp_52 [[buffer(24)]], packed_float4 device* ext_55 [[buffer(23)]], packed_float4 device* engine_contacts_52 [[buffer(25)]], CrushParams_0 constant* crush_52 [[buffer(28)]], packed_float4 device* crush_rw_52 [[buffer(27)]], packed_float4 device* crush_tab_52 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_182;
    (&kernelContext_182)->params_0 = params_52;
    (&kernelContext_182)->atom_0 = atom_52;
    (&kernelContext_182)->work_0 = work_52;
    (&kernelContext_182)->sort_0 = sort_52;
    (&kernelContext_182)->loads_0 = loads_52;
    (&kernelContext_182)->frames_0 = frames_52;
    (&kernelContext_182)->bodies_0 = bodies_52;
    (&kernelContext_182)->chunks_0 = chunks_52;
    (&kernelContext_182)->manifolds_0 = manifolds_52;
    (&kernelContext_182)->bonds_0 = bonds_52;
    (&kernelContext_182)->args_0 = args_52;
    (&kernelContext_182)->info_0 = info_52;
    (&kernelContext_182)->scan_0 = scan_52;
    (&kernelContext_182)->parts_0 = parts_52;
    (&kernelContext_182)->colliders_0 = colliders_52;
    (&kernelContext_182)->collider_info_0 = collider_info_52;
    (&kernelContext_182)->view_chunks_0 = view_chunks_52;
    (&kernelContext_182)->view_0 = view_52;
    (&kernelContext_182)->objects_0 = objects_52;
    (&kernelContext_182)->shot_bodies_0 = shot_bodies_52;
    (&kernelContext_182)->lines_0 = lines_52;
    (&kernelContext_182)->geometry_0 = geometry_52;
    (&kernelContext_182)->shots_0 = shots_52;
    (&kernelContext_182)->lp_0 = lp_52;
    (&kernelContext_182)->ext_0 = ext_55;
    (&kernelContext_182)->engine_contacts_0 = engine_contacts_52;
    (&kernelContext_182)->crush_0 = crush_52;
    (&kernelContext_182)->crush_rw_0 = crush_rw_52;
    (&kernelContext_182)->crush_tab_0 = crush_tab_52;
    threadgroup array<uint, int(1024)> g_scan_52;
    (&kernelContext_182)->g_scan_0 = &g_scan_52;
    threadgroup array<float, int(64)> g_il_best_52;
    (&kernelContext_182)->g_il_best_0 = &g_il_best_52;
    threadgroup array<float, int(256)> g_gi_x_52;
    (&kernelContext_182)->g_gi_x_0 = &g_gi_x_52;
    threadgroup array<float, int(256)> g_gi_m_52;
    (&kernelContext_182)->g_gi_m_0 = &g_gi_m_52;
    threadgroup array<uint, int(1280)> g_gi_lo_52;
    (&kernelContext_182)->g_gi_lo_0 = &g_gi_lo_52;
    threadgroup array<uint, int(1280)> g_gi_hi_52;
    (&kernelContext_182)->g_gi_hi_0 = &g_gi_hi_52;
    uint b_55 = group_1.y * 65535U + group_1.x;
    bool _S1356;
    if((params_52->shot_count_0) > 0U)
    {
        _S1356 = b_55 < ((&kernelContext_182)->params_0->body_count_0);
    }
    else
    {
        _S1356 = false;
    }
    if(_S1356)
    {
        il_run_1(b_55, thread_4.x, &kernelContext_182);
    }
    return;
}

[[kernel]] void fr_il_strike(uint3 id_49 [[thread_position_in_grid]], FractureParams_0 constant* params_53 [[buffer(0)]], atomic<uint> device* atom_53 [[buffer(5)]], uint device* work_53 [[buffer(4)]], uint device* sort_53 [[buffer(11)]], packed_float4 device* loads_53 [[buffer(12)]], packed_float4 device* frames_53 [[buffer(6)]], packed_float4 device* bodies_53 [[buffer(7)]], packed_float4 device* chunks_53 [[buffer(1)]], Record_natural_0 device* manifolds_53 [[buffer(10)]], packed_uint4 device* bonds_53 [[buffer(2)]], uint device* args_53 [[buffer(13)]], uint device* info_53 [[buffer(15)]], ScanParams_0 constant* scan_53 [[buffer(14)]], packed_float4 device* parts_53 [[buffer(3)]], packed_float4 device* colliders_53 [[buffer(8)]], packed_uint4 device* collider_info_53 [[buffer(9)]], packed_float4 device* view_chunks_53 [[buffer(17)]], ViewParams_0 constant* view_53 [[buffer(16)]], packed_float4 device* objects_53 [[buffer(18)]], uint device* shot_bodies_53 [[buffer(20)]], float device* lines_53 [[buffer(19)]], packed_float4 device* geometry_53 [[buffer(21)]], packed_float4 device* shots_53 [[buffer(22)]], packed_float4 device* lp_53 [[buffer(24)]], packed_float4 device* ext_56 [[buffer(23)]], packed_float4 device* engine_contacts_53 [[buffer(25)]], CrushParams_0 constant* crush_53 [[buffer(28)]], packed_float4 device* crush_rw_53 [[buffer(27)]], packed_float4 device* crush_tab_53 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_183;
    (&kernelContext_183)->params_0 = params_53;
    (&kernelContext_183)->atom_0 = atom_53;
    (&kernelContext_183)->work_0 = work_53;
    (&kernelContext_183)->sort_0 = sort_53;
    (&kernelContext_183)->loads_0 = loads_53;
    (&kernelContext_183)->frames_0 = frames_53;
    (&kernelContext_183)->bodies_0 = bodies_53;
    (&kernelContext_183)->chunks_0 = chunks_53;
    (&kernelContext_183)->manifolds_0 = manifolds_53;
    (&kernelContext_183)->bonds_0 = bonds_53;
    (&kernelContext_183)->args_0 = args_53;
    (&kernelContext_183)->info_0 = info_53;
    (&kernelContext_183)->scan_0 = scan_53;
    (&kernelContext_183)->parts_0 = parts_53;
    (&kernelContext_183)->colliders_0 = colliders_53;
    (&kernelContext_183)->collider_info_0 = collider_info_53;
    (&kernelContext_183)->view_chunks_0 = view_chunks_53;
    (&kernelContext_183)->view_0 = view_53;
    (&kernelContext_183)->objects_0 = objects_53;
    (&kernelContext_183)->shot_bodies_0 = shot_bodies_53;
    (&kernelContext_183)->lines_0 = lines_53;
    (&kernelContext_183)->geometry_0 = geometry_53;
    (&kernelContext_183)->shots_0 = shots_53;
    (&kernelContext_183)->lp_0 = lp_53;
    (&kernelContext_183)->ext_0 = ext_56;
    (&kernelContext_183)->engine_contacts_0 = engine_contacts_53;
    (&kernelContext_183)->crush_0 = crush_53;
    (&kernelContext_183)->crush_rw_0 = crush_rw_53;
    (&kernelContext_183)->crush_tab_0 = crush_tab_53;
    threadgroup array<uint, int(1024)> g_scan_53;
    (&kernelContext_183)->g_scan_0 = &g_scan_53;
    threadgroup array<float, int(64)> g_il_best_53;
    (&kernelContext_183)->g_il_best_0 = &g_il_best_53;
    threadgroup array<float, int(256)> g_gi_x_53;
    (&kernelContext_183)->g_gi_x_0 = &g_gi_x_53;
    threadgroup array<float, int(256)> g_gi_m_53;
    (&kernelContext_183)->g_gi_m_0 = &g_gi_m_53;
    threadgroup array<uint, int(1280)> g_gi_lo_53;
    (&kernelContext_183)->g_gi_lo_0 = &g_gi_lo_53;
    threadgroup array<uint, int(1280)> g_gi_hi_53;
    (&kernelContext_183)->g_gi_hi_0 = &g_gi_hi_53;
    if((params_53->shot_count_0) > 0U)
    {
        il_strike_1(id_49.x, &kernelContext_183);
    }
    return;
}

[[kernel]] void fr_il_mark(uint3 id_50 [[thread_position_in_grid]], FractureParams_0 constant* params_54 [[buffer(0)]], atomic<uint> device* atom_54 [[buffer(5)]], uint device* work_54 [[buffer(4)]], uint device* sort_54 [[buffer(11)]], packed_float4 device* loads_54 [[buffer(12)]], packed_float4 device* frames_54 [[buffer(6)]], packed_float4 device* bodies_54 [[buffer(7)]], packed_float4 device* chunks_54 [[buffer(1)]], Record_natural_0 device* manifolds_54 [[buffer(10)]], packed_uint4 device* bonds_54 [[buffer(2)]], uint device* args_54 [[buffer(13)]], uint device* info_54 [[buffer(15)]], ScanParams_0 constant* scan_54 [[buffer(14)]], packed_float4 device* parts_54 [[buffer(3)]], packed_float4 device* colliders_54 [[buffer(8)]], packed_uint4 device* collider_info_54 [[buffer(9)]], packed_float4 device* view_chunks_54 [[buffer(17)]], ViewParams_0 constant* view_54 [[buffer(16)]], packed_float4 device* objects_54 [[buffer(18)]], uint device* shot_bodies_54 [[buffer(20)]], float device* lines_54 [[buffer(19)]], packed_float4 device* geometry_54 [[buffer(21)]], packed_float4 device* shots_54 [[buffer(22)]], packed_float4 device* lp_54 [[buffer(24)]], packed_float4 device* ext_57 [[buffer(23)]], packed_float4 device* engine_contacts_54 [[buffer(25)]], CrushParams_0 constant* crush_54 [[buffer(28)]], packed_float4 device* crush_rw_54 [[buffer(27)]], packed_float4 device* crush_tab_54 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_184;
    (&kernelContext_184)->params_0 = params_54;
    (&kernelContext_184)->atom_0 = atom_54;
    (&kernelContext_184)->work_0 = work_54;
    (&kernelContext_184)->sort_0 = sort_54;
    (&kernelContext_184)->loads_0 = loads_54;
    (&kernelContext_184)->frames_0 = frames_54;
    (&kernelContext_184)->bodies_0 = bodies_54;
    (&kernelContext_184)->chunks_0 = chunks_54;
    (&kernelContext_184)->manifolds_0 = manifolds_54;
    (&kernelContext_184)->bonds_0 = bonds_54;
    (&kernelContext_184)->args_0 = args_54;
    (&kernelContext_184)->info_0 = info_54;
    (&kernelContext_184)->scan_0 = scan_54;
    (&kernelContext_184)->parts_0 = parts_54;
    (&kernelContext_184)->colliders_0 = colliders_54;
    (&kernelContext_184)->collider_info_0 = collider_info_54;
    (&kernelContext_184)->view_chunks_0 = view_chunks_54;
    (&kernelContext_184)->view_0 = view_54;
    (&kernelContext_184)->objects_0 = objects_54;
    (&kernelContext_184)->shot_bodies_0 = shot_bodies_54;
    (&kernelContext_184)->lines_0 = lines_54;
    (&kernelContext_184)->geometry_0 = geometry_54;
    (&kernelContext_184)->shots_0 = shots_54;
    (&kernelContext_184)->lp_0 = lp_54;
    (&kernelContext_184)->ext_0 = ext_57;
    (&kernelContext_184)->engine_contacts_0 = engine_contacts_54;
    (&kernelContext_184)->crush_0 = crush_54;
    (&kernelContext_184)->crush_rw_0 = crush_rw_54;
    (&kernelContext_184)->crush_tab_0 = crush_tab_54;
    threadgroup array<uint, int(1024)> g_scan_54;
    (&kernelContext_184)->g_scan_0 = &g_scan_54;
    threadgroup array<float, int(64)> g_il_best_54;
    (&kernelContext_184)->g_il_best_0 = &g_il_best_54;
    threadgroup array<float, int(256)> g_gi_x_54;
    (&kernelContext_184)->g_gi_x_0 = &g_gi_x_54;
    threadgroup array<float, int(256)> g_gi_m_54;
    (&kernelContext_184)->g_gi_m_0 = &g_gi_m_54;
    threadgroup array<uint, int(1280)> g_gi_lo_54;
    (&kernelContext_184)->g_gi_lo_0 = &g_gi_lo_54;
    threadgroup array<uint, int(1280)> g_gi_hi_54;
    (&kernelContext_184)->g_gi_hi_0 = &g_gi_hi_54;
    if((params_54->shot_count_0) > 0U)
    {
        il_mark_1(id_50.x, &kernelContext_184);
    }
    return;
}

[[kernel]] void fr_il_carry(uint3 id_51 [[thread_position_in_grid]], FractureParams_0 constant* params_55 [[buffer(0)]], atomic<uint> device* atom_55 [[buffer(5)]], uint device* work_55 [[buffer(4)]], uint device* sort_55 [[buffer(11)]], packed_float4 device* loads_55 [[buffer(12)]], packed_float4 device* frames_55 [[buffer(6)]], packed_float4 device* bodies_55 [[buffer(7)]], packed_float4 device* chunks_55 [[buffer(1)]], Record_natural_0 device* manifolds_55 [[buffer(10)]], packed_uint4 device* bonds_55 [[buffer(2)]], uint device* args_55 [[buffer(13)]], uint device* info_55 [[buffer(15)]], ScanParams_0 constant* scan_55 [[buffer(14)]], packed_float4 device* parts_55 [[buffer(3)]], packed_float4 device* colliders_55 [[buffer(8)]], packed_uint4 device* collider_info_55 [[buffer(9)]], packed_float4 device* view_chunks_55 [[buffer(17)]], ViewParams_0 constant* view_55 [[buffer(16)]], packed_float4 device* objects_55 [[buffer(18)]], uint device* shot_bodies_55 [[buffer(20)]], float device* lines_55 [[buffer(19)]], packed_float4 device* geometry_55 [[buffer(21)]], packed_float4 device* shots_55 [[buffer(22)]], packed_float4 device* lp_55 [[buffer(24)]], packed_float4 device* ext_58 [[buffer(23)]], packed_float4 device* engine_contacts_55 [[buffer(25)]], CrushParams_0 constant* crush_55 [[buffer(28)]], packed_float4 device* crush_rw_55 [[buffer(27)]], packed_float4 device* crush_tab_55 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_185;
    (&kernelContext_185)->params_0 = params_55;
    (&kernelContext_185)->atom_0 = atom_55;
    (&kernelContext_185)->work_0 = work_55;
    (&kernelContext_185)->sort_0 = sort_55;
    (&kernelContext_185)->loads_0 = loads_55;
    (&kernelContext_185)->frames_0 = frames_55;
    (&kernelContext_185)->bodies_0 = bodies_55;
    (&kernelContext_185)->chunks_0 = chunks_55;
    (&kernelContext_185)->manifolds_0 = manifolds_55;
    (&kernelContext_185)->bonds_0 = bonds_55;
    (&kernelContext_185)->args_0 = args_55;
    (&kernelContext_185)->info_0 = info_55;
    (&kernelContext_185)->scan_0 = scan_55;
    (&kernelContext_185)->parts_0 = parts_55;
    (&kernelContext_185)->colliders_0 = colliders_55;
    (&kernelContext_185)->collider_info_0 = collider_info_55;
    (&kernelContext_185)->view_chunks_0 = view_chunks_55;
    (&kernelContext_185)->view_0 = view_55;
    (&kernelContext_185)->objects_0 = objects_55;
    (&kernelContext_185)->shot_bodies_0 = shot_bodies_55;
    (&kernelContext_185)->lines_0 = lines_55;
    (&kernelContext_185)->geometry_0 = geometry_55;
    (&kernelContext_185)->shots_0 = shots_55;
    (&kernelContext_185)->lp_0 = lp_55;
    (&kernelContext_185)->ext_0 = ext_58;
    (&kernelContext_185)->engine_contacts_0 = engine_contacts_55;
    (&kernelContext_185)->crush_0 = crush_55;
    (&kernelContext_185)->crush_rw_0 = crush_rw_55;
    (&kernelContext_185)->crush_tab_0 = crush_tab_55;
    threadgroup array<uint, int(1024)> g_scan_55;
    (&kernelContext_185)->g_scan_0 = &g_scan_55;
    threadgroup array<float, int(64)> g_il_best_55;
    (&kernelContext_185)->g_il_best_0 = &g_il_best_55;
    threadgroup array<float, int(256)> g_gi_x_55;
    (&kernelContext_185)->g_gi_x_0 = &g_gi_x_55;
    threadgroup array<float, int(256)> g_gi_m_55;
    (&kernelContext_185)->g_gi_m_0 = &g_gi_m_55;
    threadgroup array<uint, int(1280)> g_gi_lo_55;
    (&kernelContext_185)->g_gi_lo_0 = &g_gi_lo_55;
    threadgroup array<uint, int(1280)> g_gi_hi_55;
    (&kernelContext_185)->g_gi_hi_0 = &g_gi_hi_55;
    if((params_55->shot_count_0) > 0U)
    {
        il_carry_1(id_51.x, &kernelContext_185);
    }
    return;
}

[[kernel]] void fr_il_breaks(uint3 id_52 [[thread_position_in_grid]], FractureParams_0 constant* params_56 [[buffer(0)]], atomic<uint> device* atom_56 [[buffer(5)]], uint device* work_56 [[buffer(4)]], uint device* sort_56 [[buffer(11)]], packed_float4 device* loads_56 [[buffer(12)]], packed_float4 device* frames_56 [[buffer(6)]], packed_float4 device* bodies_56 [[buffer(7)]], packed_float4 device* chunks_56 [[buffer(1)]], Record_natural_0 device* manifolds_56 [[buffer(10)]], packed_uint4 device* bonds_56 [[buffer(2)]], uint device* args_56 [[buffer(13)]], uint device* info_56 [[buffer(15)]], ScanParams_0 constant* scan_56 [[buffer(14)]], packed_float4 device* parts_56 [[buffer(3)]], packed_float4 device* colliders_56 [[buffer(8)]], packed_uint4 device* collider_info_56 [[buffer(9)]], packed_float4 device* view_chunks_56 [[buffer(17)]], ViewParams_0 constant* view_56 [[buffer(16)]], packed_float4 device* objects_56 [[buffer(18)]], uint device* shot_bodies_56 [[buffer(20)]], float device* lines_56 [[buffer(19)]], packed_float4 device* geometry_56 [[buffer(21)]], packed_float4 device* shots_56 [[buffer(22)]], packed_float4 device* lp_56 [[buffer(24)]], packed_float4 device* ext_59 [[buffer(23)]], packed_float4 device* engine_contacts_56 [[buffer(25)]], CrushParams_0 constant* crush_56 [[buffer(28)]], packed_float4 device* crush_rw_56 [[buffer(27)]], packed_float4 device* crush_tab_56 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_186;
    (&kernelContext_186)->params_0 = params_56;
    (&kernelContext_186)->atom_0 = atom_56;
    (&kernelContext_186)->work_0 = work_56;
    (&kernelContext_186)->sort_0 = sort_56;
    (&kernelContext_186)->loads_0 = loads_56;
    (&kernelContext_186)->frames_0 = frames_56;
    (&kernelContext_186)->bodies_0 = bodies_56;
    (&kernelContext_186)->chunks_0 = chunks_56;
    (&kernelContext_186)->manifolds_0 = manifolds_56;
    (&kernelContext_186)->bonds_0 = bonds_56;
    (&kernelContext_186)->args_0 = args_56;
    (&kernelContext_186)->info_0 = info_56;
    (&kernelContext_186)->scan_0 = scan_56;
    (&kernelContext_186)->parts_0 = parts_56;
    (&kernelContext_186)->colliders_0 = colliders_56;
    (&kernelContext_186)->collider_info_0 = collider_info_56;
    (&kernelContext_186)->view_chunks_0 = view_chunks_56;
    (&kernelContext_186)->view_0 = view_56;
    (&kernelContext_186)->objects_0 = objects_56;
    (&kernelContext_186)->shot_bodies_0 = shot_bodies_56;
    (&kernelContext_186)->lines_0 = lines_56;
    (&kernelContext_186)->geometry_0 = geometry_56;
    (&kernelContext_186)->shots_0 = shots_56;
    (&kernelContext_186)->lp_0 = lp_56;
    (&kernelContext_186)->ext_0 = ext_59;
    (&kernelContext_186)->engine_contacts_0 = engine_contacts_56;
    (&kernelContext_186)->crush_0 = crush_56;
    (&kernelContext_186)->crush_rw_0 = crush_rw_56;
    (&kernelContext_186)->crush_tab_0 = crush_tab_56;
    threadgroup array<uint, int(1024)> g_scan_56;
    (&kernelContext_186)->g_scan_0 = &g_scan_56;
    threadgroup array<float, int(64)> g_il_best_56;
    (&kernelContext_186)->g_il_best_0 = &g_il_best_56;
    threadgroup array<float, int(256)> g_gi_x_56;
    (&kernelContext_186)->g_gi_x_0 = &g_gi_x_56;
    threadgroup array<float, int(256)> g_gi_m_56;
    (&kernelContext_186)->g_gi_m_0 = &g_gi_m_56;
    threadgroup array<uint, int(1280)> g_gi_lo_56;
    (&kernelContext_186)->g_gi_lo_0 = &g_gi_lo_56;
    threadgroup array<uint, int(1280)> g_gi_hi_56;
    (&kernelContext_186)->g_gi_hi_0 = &g_gi_hi_56;
    if((params_56->shot_count_0) > 0U)
    {
        il_breaks_1(id_52.x, &kernelContext_186);
    }
    return;
}

[[kernel]] void fr_csl_begin(uint3 id_53 [[thread_position_in_grid]], FractureParams_0 constant* params_57 [[buffer(0)]], atomic<uint> device* atom_57 [[buffer(5)]], uint device* work_57 [[buffer(4)]], uint device* sort_57 [[buffer(11)]], packed_float4 device* loads_57 [[buffer(12)]], packed_float4 device* frames_57 [[buffer(6)]], packed_float4 device* bodies_57 [[buffer(7)]], packed_float4 device* chunks_57 [[buffer(1)]], Record_natural_0 device* manifolds_57 [[buffer(10)]], packed_uint4 device* bonds_57 [[buffer(2)]], uint device* args_57 [[buffer(13)]], uint device* info_57 [[buffer(15)]], ScanParams_0 constant* scan_57 [[buffer(14)]], packed_float4 device* parts_57 [[buffer(3)]], packed_float4 device* colliders_57 [[buffer(8)]], packed_uint4 device* collider_info_57 [[buffer(9)]], packed_float4 device* view_chunks_57 [[buffer(17)]], ViewParams_0 constant* view_57 [[buffer(16)]], packed_float4 device* objects_57 [[buffer(18)]], uint device* shot_bodies_57 [[buffer(20)]], float device* lines_57 [[buffer(19)]], packed_float4 device* geometry_57 [[buffer(21)]], packed_float4 device* shots_57 [[buffer(22)]], packed_float4 device* lp_57 [[buffer(24)]], packed_float4 device* ext_60 [[buffer(23)]], packed_float4 device* engine_contacts_57 [[buffer(25)]], CrushParams_0 constant* crush_57 [[buffer(28)]], packed_float4 device* crush_rw_57 [[buffer(27)]], packed_float4 device* crush_tab_57 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_187;
    (&kernelContext_187)->params_0 = params_57;
    (&kernelContext_187)->atom_0 = atom_57;
    (&kernelContext_187)->work_0 = work_57;
    (&kernelContext_187)->sort_0 = sort_57;
    (&kernelContext_187)->loads_0 = loads_57;
    (&kernelContext_187)->frames_0 = frames_57;
    (&kernelContext_187)->bodies_0 = bodies_57;
    (&kernelContext_187)->chunks_0 = chunks_57;
    (&kernelContext_187)->manifolds_0 = manifolds_57;
    (&kernelContext_187)->bonds_0 = bonds_57;
    (&kernelContext_187)->args_0 = args_57;
    (&kernelContext_187)->info_0 = info_57;
    (&kernelContext_187)->scan_0 = scan_57;
    (&kernelContext_187)->parts_0 = parts_57;
    (&kernelContext_187)->colliders_0 = colliders_57;
    (&kernelContext_187)->collider_info_0 = collider_info_57;
    (&kernelContext_187)->view_chunks_0 = view_chunks_57;
    (&kernelContext_187)->view_0 = view_57;
    (&kernelContext_187)->objects_0 = objects_57;
    (&kernelContext_187)->shot_bodies_0 = shot_bodies_57;
    (&kernelContext_187)->lines_0 = lines_57;
    (&kernelContext_187)->geometry_0 = geometry_57;
    (&kernelContext_187)->shots_0 = shots_57;
    (&kernelContext_187)->lp_0 = lp_57;
    (&kernelContext_187)->ext_0 = ext_60;
    (&kernelContext_187)->engine_contacts_0 = engine_contacts_57;
    (&kernelContext_187)->crush_0 = crush_57;
    (&kernelContext_187)->crush_rw_0 = crush_rw_57;
    (&kernelContext_187)->crush_tab_0 = crush_tab_57;
    threadgroup array<uint, int(1024)> g_scan_57;
    (&kernelContext_187)->g_scan_0 = &g_scan_57;
    threadgroup array<float, int(64)> g_il_best_57;
    (&kernelContext_187)->g_il_best_0 = &g_il_best_57;
    threadgroup array<float, int(256)> g_gi_x_57;
    (&kernelContext_187)->g_gi_x_0 = &g_gi_x_57;
    threadgroup array<float, int(256)> g_gi_m_57;
    (&kernelContext_187)->g_gi_m_0 = &g_gi_m_57;
    threadgroup array<uint, int(1280)> g_gi_lo_57;
    (&kernelContext_187)->g_gi_lo_0 = &g_gi_lo_57;
    threadgroup array<uint, int(1280)> g_gi_hi_57;
    (&kernelContext_187)->g_gi_hi_0 = &g_gi_hi_57;
    il_begin_0(id_53.x, &kernelContext_187);
    return;
}

[[kernel]] void fr_csl_tube_count(uint3 id_54 [[thread_position_in_grid]], FractureParams_0 constant* params_58 [[buffer(0)]], atomic<uint> device* atom_58 [[buffer(5)]], uint device* work_58 [[buffer(4)]], uint device* sort_58 [[buffer(11)]], packed_float4 device* loads_58 [[buffer(12)]], packed_float4 device* frames_58 [[buffer(6)]], packed_float4 device* bodies_58 [[buffer(7)]], packed_float4 device* chunks_58 [[buffer(1)]], Record_natural_0 device* manifolds_58 [[buffer(10)]], packed_uint4 device* bonds_58 [[buffer(2)]], uint device* args_58 [[buffer(13)]], uint device* info_58 [[buffer(15)]], ScanParams_0 constant* scan_58 [[buffer(14)]], packed_float4 device* parts_58 [[buffer(3)]], packed_float4 device* colliders_58 [[buffer(8)]], packed_uint4 device* collider_info_58 [[buffer(9)]], packed_float4 device* view_chunks_58 [[buffer(17)]], ViewParams_0 constant* view_58 [[buffer(16)]], packed_float4 device* objects_58 [[buffer(18)]], uint device* shot_bodies_58 [[buffer(20)]], float device* lines_58 [[buffer(19)]], packed_float4 device* geometry_58 [[buffer(21)]], packed_float4 device* shots_58 [[buffer(22)]], packed_float4 device* lp_58 [[buffer(24)]], packed_float4 device* ext_61 [[buffer(23)]], packed_float4 device* engine_contacts_58 [[buffer(25)]], CrushParams_0 constant* crush_58 [[buffer(28)]], packed_float4 device* crush_rw_58 [[buffer(27)]], packed_float4 device* crush_tab_58 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_188;
    (&kernelContext_188)->params_0 = params_58;
    (&kernelContext_188)->atom_0 = atom_58;
    (&kernelContext_188)->work_0 = work_58;
    (&kernelContext_188)->sort_0 = sort_58;
    (&kernelContext_188)->loads_0 = loads_58;
    (&kernelContext_188)->frames_0 = frames_58;
    (&kernelContext_188)->bodies_0 = bodies_58;
    (&kernelContext_188)->chunks_0 = chunks_58;
    (&kernelContext_188)->manifolds_0 = manifolds_58;
    (&kernelContext_188)->bonds_0 = bonds_58;
    (&kernelContext_188)->args_0 = args_58;
    (&kernelContext_188)->info_0 = info_58;
    (&kernelContext_188)->scan_0 = scan_58;
    (&kernelContext_188)->parts_0 = parts_58;
    (&kernelContext_188)->colliders_0 = colliders_58;
    (&kernelContext_188)->collider_info_0 = collider_info_58;
    (&kernelContext_188)->view_chunks_0 = view_chunks_58;
    (&kernelContext_188)->view_0 = view_58;
    (&kernelContext_188)->objects_0 = objects_58;
    (&kernelContext_188)->shot_bodies_0 = shot_bodies_58;
    (&kernelContext_188)->lines_0 = lines_58;
    (&kernelContext_188)->geometry_0 = geometry_58;
    (&kernelContext_188)->shots_0 = shots_58;
    (&kernelContext_188)->lp_0 = lp_58;
    (&kernelContext_188)->ext_0 = ext_61;
    (&kernelContext_188)->engine_contacts_0 = engine_contacts_58;
    (&kernelContext_188)->crush_0 = crush_58;
    (&kernelContext_188)->crush_rw_0 = crush_rw_58;
    (&kernelContext_188)->crush_tab_0 = crush_tab_58;
    threadgroup array<uint, int(1024)> g_scan_58;
    (&kernelContext_188)->g_scan_0 = &g_scan_58;
    threadgroup array<float, int(64)> g_il_best_58;
    (&kernelContext_188)->g_il_best_0 = &g_il_best_58;
    threadgroup array<float, int(256)> g_gi_x_58;
    (&kernelContext_188)->g_gi_x_0 = &g_gi_x_58;
    threadgroup array<float, int(256)> g_gi_m_58;
    (&kernelContext_188)->g_gi_m_0 = &g_gi_m_58;
    threadgroup array<uint, int(1280)> g_gi_lo_58;
    (&kernelContext_188)->g_gi_lo_0 = &g_gi_lo_58;
    threadgroup array<uint, int(1280)> g_gi_hi_58;
    (&kernelContext_188)->g_gi_hi_0 = &g_gi_hi_58;
    il_tube_count_0(id_54.x, &kernelContext_188);
    return;
}

[[kernel]] void fr_csl_tube_base(uint3 id_55 [[thread_position_in_grid]], FractureParams_0 constant* params_59 [[buffer(0)]], atomic<uint> device* atom_59 [[buffer(5)]], uint device* work_59 [[buffer(4)]], uint device* sort_59 [[buffer(11)]], packed_float4 device* loads_59 [[buffer(12)]], packed_float4 device* frames_59 [[buffer(6)]], packed_float4 device* bodies_59 [[buffer(7)]], packed_float4 device* chunks_59 [[buffer(1)]], Record_natural_0 device* manifolds_59 [[buffer(10)]], packed_uint4 device* bonds_59 [[buffer(2)]], uint device* args_59 [[buffer(13)]], uint device* info_59 [[buffer(15)]], ScanParams_0 constant* scan_59 [[buffer(14)]], packed_float4 device* parts_59 [[buffer(3)]], packed_float4 device* colliders_59 [[buffer(8)]], packed_uint4 device* collider_info_59 [[buffer(9)]], packed_float4 device* view_chunks_59 [[buffer(17)]], ViewParams_0 constant* view_59 [[buffer(16)]], packed_float4 device* objects_59 [[buffer(18)]], uint device* shot_bodies_59 [[buffer(20)]], float device* lines_59 [[buffer(19)]], packed_float4 device* geometry_59 [[buffer(21)]], packed_float4 device* shots_59 [[buffer(22)]], packed_float4 device* lp_59 [[buffer(24)]], packed_float4 device* ext_62 [[buffer(23)]], packed_float4 device* engine_contacts_59 [[buffer(25)]], CrushParams_0 constant* crush_59 [[buffer(28)]], packed_float4 device* crush_rw_59 [[buffer(27)]], packed_float4 device* crush_tab_59 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_189;
    (&kernelContext_189)->params_0 = params_59;
    (&kernelContext_189)->atom_0 = atom_59;
    (&kernelContext_189)->work_0 = work_59;
    (&kernelContext_189)->sort_0 = sort_59;
    (&kernelContext_189)->loads_0 = loads_59;
    (&kernelContext_189)->frames_0 = frames_59;
    (&kernelContext_189)->bodies_0 = bodies_59;
    (&kernelContext_189)->chunks_0 = chunks_59;
    (&kernelContext_189)->manifolds_0 = manifolds_59;
    (&kernelContext_189)->bonds_0 = bonds_59;
    (&kernelContext_189)->args_0 = args_59;
    (&kernelContext_189)->info_0 = info_59;
    (&kernelContext_189)->scan_0 = scan_59;
    (&kernelContext_189)->parts_0 = parts_59;
    (&kernelContext_189)->colliders_0 = colliders_59;
    (&kernelContext_189)->collider_info_0 = collider_info_59;
    (&kernelContext_189)->view_chunks_0 = view_chunks_59;
    (&kernelContext_189)->view_0 = view_59;
    (&kernelContext_189)->objects_0 = objects_59;
    (&kernelContext_189)->shot_bodies_0 = shot_bodies_59;
    (&kernelContext_189)->lines_0 = lines_59;
    (&kernelContext_189)->geometry_0 = geometry_59;
    (&kernelContext_189)->shots_0 = shots_59;
    (&kernelContext_189)->lp_0 = lp_59;
    (&kernelContext_189)->ext_0 = ext_62;
    (&kernelContext_189)->engine_contacts_0 = engine_contacts_59;
    (&kernelContext_189)->crush_0 = crush_59;
    (&kernelContext_189)->crush_rw_0 = crush_rw_59;
    (&kernelContext_189)->crush_tab_0 = crush_tab_59;
    threadgroup array<uint, int(1024)> g_scan_59;
    (&kernelContext_189)->g_scan_0 = &g_scan_59;
    threadgroup array<float, int(64)> g_il_best_59;
    (&kernelContext_189)->g_il_best_0 = &g_il_best_59;
    threadgroup array<float, int(256)> g_gi_x_59;
    (&kernelContext_189)->g_gi_x_0 = &g_gi_x_59;
    threadgroup array<float, int(256)> g_gi_m_59;
    (&kernelContext_189)->g_gi_m_0 = &g_gi_m_59;
    threadgroup array<uint, int(1280)> g_gi_lo_59;
    (&kernelContext_189)->g_gi_lo_0 = &g_gi_lo_59;
    threadgroup array<uint, int(1280)> g_gi_hi_59;
    (&kernelContext_189)->g_gi_hi_0 = &g_gi_hi_59;
    il_tube_base_0(id_55.x, &kernelContext_189);
    return;
}

[[kernel]] void fr_csl_tube_collect(uint3 id_56 [[thread_position_in_grid]], FractureParams_0 constant* params_60 [[buffer(0)]], atomic<uint> device* atom_60 [[buffer(5)]], uint device* work_60 [[buffer(4)]], uint device* sort_60 [[buffer(11)]], packed_float4 device* loads_60 [[buffer(12)]], packed_float4 device* frames_60 [[buffer(6)]], packed_float4 device* bodies_60 [[buffer(7)]], packed_float4 device* chunks_60 [[buffer(1)]], Record_natural_0 device* manifolds_60 [[buffer(10)]], packed_uint4 device* bonds_60 [[buffer(2)]], uint device* args_60 [[buffer(13)]], uint device* info_60 [[buffer(15)]], ScanParams_0 constant* scan_60 [[buffer(14)]], packed_float4 device* parts_60 [[buffer(3)]], packed_float4 device* colliders_60 [[buffer(8)]], packed_uint4 device* collider_info_60 [[buffer(9)]], packed_float4 device* view_chunks_60 [[buffer(17)]], ViewParams_0 constant* view_60 [[buffer(16)]], packed_float4 device* objects_60 [[buffer(18)]], uint device* shot_bodies_60 [[buffer(20)]], float device* lines_60 [[buffer(19)]], packed_float4 device* geometry_60 [[buffer(21)]], packed_float4 device* shots_60 [[buffer(22)]], packed_float4 device* lp_60 [[buffer(24)]], packed_float4 device* ext_63 [[buffer(23)]], packed_float4 device* engine_contacts_60 [[buffer(25)]], CrushParams_0 constant* crush_60 [[buffer(28)]], packed_float4 device* crush_rw_60 [[buffer(27)]], packed_float4 device* crush_tab_60 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_190;
    (&kernelContext_190)->params_0 = params_60;
    (&kernelContext_190)->atom_0 = atom_60;
    (&kernelContext_190)->work_0 = work_60;
    (&kernelContext_190)->sort_0 = sort_60;
    (&kernelContext_190)->loads_0 = loads_60;
    (&kernelContext_190)->frames_0 = frames_60;
    (&kernelContext_190)->bodies_0 = bodies_60;
    (&kernelContext_190)->chunks_0 = chunks_60;
    (&kernelContext_190)->manifolds_0 = manifolds_60;
    (&kernelContext_190)->bonds_0 = bonds_60;
    (&kernelContext_190)->args_0 = args_60;
    (&kernelContext_190)->info_0 = info_60;
    (&kernelContext_190)->scan_0 = scan_60;
    (&kernelContext_190)->parts_0 = parts_60;
    (&kernelContext_190)->colliders_0 = colliders_60;
    (&kernelContext_190)->collider_info_0 = collider_info_60;
    (&kernelContext_190)->view_chunks_0 = view_chunks_60;
    (&kernelContext_190)->view_0 = view_60;
    (&kernelContext_190)->objects_0 = objects_60;
    (&kernelContext_190)->shot_bodies_0 = shot_bodies_60;
    (&kernelContext_190)->lines_0 = lines_60;
    (&kernelContext_190)->geometry_0 = geometry_60;
    (&kernelContext_190)->shots_0 = shots_60;
    (&kernelContext_190)->lp_0 = lp_60;
    (&kernelContext_190)->ext_0 = ext_63;
    (&kernelContext_190)->engine_contacts_0 = engine_contacts_60;
    (&kernelContext_190)->crush_0 = crush_60;
    (&kernelContext_190)->crush_rw_0 = crush_rw_60;
    (&kernelContext_190)->crush_tab_0 = crush_tab_60;
    threadgroup array<uint, int(1024)> g_scan_60;
    (&kernelContext_190)->g_scan_0 = &g_scan_60;
    threadgroup array<float, int(64)> g_il_best_60;
    (&kernelContext_190)->g_il_best_0 = &g_il_best_60;
    threadgroup array<float, int(256)> g_gi_x_60;
    (&kernelContext_190)->g_gi_x_0 = &g_gi_x_60;
    threadgroup array<float, int(256)> g_gi_m_60;
    (&kernelContext_190)->g_gi_m_0 = &g_gi_m_60;
    threadgroup array<uint, int(1280)> g_gi_lo_60;
    (&kernelContext_190)->g_gi_lo_0 = &g_gi_lo_60;
    threadgroup array<uint, int(1280)> g_gi_hi_60;
    (&kernelContext_190)->g_gi_hi_0 = &g_gi_hi_60;
    il_tube_collect_0(id_56.x, &kernelContext_190);
    return;
}

[[kernel]] void fr_csl_run(uint3 group_2 [[threadgroup_position_in_grid]], uint3 thread_5 [[thread_position_in_threadgroup]], FractureParams_0 constant* params_61 [[buffer(0)]], atomic<uint> device* atom_61 [[buffer(5)]], uint device* work_61 [[buffer(4)]], uint device* sort_61 [[buffer(11)]], packed_float4 device* loads_61 [[buffer(12)]], packed_float4 device* frames_61 [[buffer(6)]], packed_float4 device* bodies_61 [[buffer(7)]], packed_float4 device* chunks_61 [[buffer(1)]], Record_natural_0 device* manifolds_61 [[buffer(10)]], packed_uint4 device* bonds_61 [[buffer(2)]], uint device* args_61 [[buffer(13)]], uint device* info_61 [[buffer(15)]], ScanParams_0 constant* scan_61 [[buffer(14)]], packed_float4 device* parts_61 [[buffer(3)]], packed_float4 device* colliders_61 [[buffer(8)]], packed_uint4 device* collider_info_61 [[buffer(9)]], packed_float4 device* view_chunks_61 [[buffer(17)]], ViewParams_0 constant* view_61 [[buffer(16)]], packed_float4 device* objects_61 [[buffer(18)]], uint device* shot_bodies_61 [[buffer(20)]], float device* lines_61 [[buffer(19)]], packed_float4 device* geometry_61 [[buffer(21)]], packed_float4 device* shots_61 [[buffer(22)]], packed_float4 device* lp_61 [[buffer(24)]], packed_float4 device* ext_64 [[buffer(23)]], packed_float4 device* engine_contacts_61 [[buffer(25)]], CrushParams_0 constant* crush_61 [[buffer(28)]], packed_float4 device* crush_rw_61 [[buffer(27)]], packed_float4 device* crush_tab_61 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_191;
    (&kernelContext_191)->params_0 = params_61;
    (&kernelContext_191)->atom_0 = atom_61;
    (&kernelContext_191)->work_0 = work_61;
    (&kernelContext_191)->sort_0 = sort_61;
    (&kernelContext_191)->loads_0 = loads_61;
    (&kernelContext_191)->frames_0 = frames_61;
    (&kernelContext_191)->bodies_0 = bodies_61;
    (&kernelContext_191)->chunks_0 = chunks_61;
    (&kernelContext_191)->manifolds_0 = manifolds_61;
    (&kernelContext_191)->bonds_0 = bonds_61;
    (&kernelContext_191)->args_0 = args_61;
    (&kernelContext_191)->info_0 = info_61;
    (&kernelContext_191)->scan_0 = scan_61;
    (&kernelContext_191)->parts_0 = parts_61;
    (&kernelContext_191)->colliders_0 = colliders_61;
    (&kernelContext_191)->collider_info_0 = collider_info_61;
    (&kernelContext_191)->view_chunks_0 = view_chunks_61;
    (&kernelContext_191)->view_0 = view_61;
    (&kernelContext_191)->objects_0 = objects_61;
    (&kernelContext_191)->shot_bodies_0 = shot_bodies_61;
    (&kernelContext_191)->lines_0 = lines_61;
    (&kernelContext_191)->geometry_0 = geometry_61;
    (&kernelContext_191)->shots_0 = shots_61;
    (&kernelContext_191)->lp_0 = lp_61;
    (&kernelContext_191)->ext_0 = ext_64;
    (&kernelContext_191)->engine_contacts_0 = engine_contacts_61;
    (&kernelContext_191)->crush_0 = crush_61;
    (&kernelContext_191)->crush_rw_0 = crush_rw_61;
    (&kernelContext_191)->crush_tab_0 = crush_tab_61;
    threadgroup array<uint, int(1024)> g_scan_61;
    (&kernelContext_191)->g_scan_0 = &g_scan_61;
    threadgroup array<float, int(64)> g_il_best_61;
    (&kernelContext_191)->g_il_best_0 = &g_il_best_61;
    threadgroup array<float, int(256)> g_gi_x_61;
    (&kernelContext_191)->g_gi_x_0 = &g_gi_x_61;
    threadgroup array<float, int(256)> g_gi_m_61;
    (&kernelContext_191)->g_gi_m_0 = &g_gi_m_61;
    threadgroup array<uint, int(1280)> g_gi_lo_61;
    (&kernelContext_191)->g_gi_lo_0 = &g_gi_lo_61;
    threadgroup array<uint, int(1280)> g_gi_hi_61;
    (&kernelContext_191)->g_gi_hi_0 = &g_gi_hi_61;
    uint _S1357 = w_cs_bodies_0(&kernelContext_191);
    il_run_0(*((&kernelContext_191)->work_0+(_S1357 + group_2.x)), thread_5.x, &kernelContext_191);
    return;
}

[[kernel]] void fr_csl_strike(uint3 id_57 [[thread_position_in_grid]], FractureParams_0 constant* params_62 [[buffer(0)]], atomic<uint> device* atom_62 [[buffer(5)]], uint device* work_62 [[buffer(4)]], uint device* sort_62 [[buffer(11)]], packed_float4 device* loads_62 [[buffer(12)]], packed_float4 device* frames_62 [[buffer(6)]], packed_float4 device* bodies_62 [[buffer(7)]], packed_float4 device* chunks_62 [[buffer(1)]], Record_natural_0 device* manifolds_62 [[buffer(10)]], packed_uint4 device* bonds_62 [[buffer(2)]], uint device* args_62 [[buffer(13)]], uint device* info_62 [[buffer(15)]], ScanParams_0 constant* scan_62 [[buffer(14)]], packed_float4 device* parts_62 [[buffer(3)]], packed_float4 device* colliders_62 [[buffer(8)]], packed_uint4 device* collider_info_62 [[buffer(9)]], packed_float4 device* view_chunks_62 [[buffer(17)]], ViewParams_0 constant* view_62 [[buffer(16)]], packed_float4 device* objects_62 [[buffer(18)]], uint device* shot_bodies_62 [[buffer(20)]], float device* lines_62 [[buffer(19)]], packed_float4 device* geometry_62 [[buffer(21)]], packed_float4 device* shots_62 [[buffer(22)]], packed_float4 device* lp_62 [[buffer(24)]], packed_float4 device* ext_65 [[buffer(23)]], packed_float4 device* engine_contacts_62 [[buffer(25)]], CrushParams_0 constant* crush_62 [[buffer(28)]], packed_float4 device* crush_rw_62 [[buffer(27)]], packed_float4 device* crush_tab_62 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_192;
    (&kernelContext_192)->params_0 = params_62;
    (&kernelContext_192)->atom_0 = atom_62;
    (&kernelContext_192)->work_0 = work_62;
    (&kernelContext_192)->sort_0 = sort_62;
    (&kernelContext_192)->loads_0 = loads_62;
    (&kernelContext_192)->frames_0 = frames_62;
    (&kernelContext_192)->bodies_0 = bodies_62;
    (&kernelContext_192)->chunks_0 = chunks_62;
    (&kernelContext_192)->manifolds_0 = manifolds_62;
    (&kernelContext_192)->bonds_0 = bonds_62;
    (&kernelContext_192)->args_0 = args_62;
    (&kernelContext_192)->info_0 = info_62;
    (&kernelContext_192)->scan_0 = scan_62;
    (&kernelContext_192)->parts_0 = parts_62;
    (&kernelContext_192)->colliders_0 = colliders_62;
    (&kernelContext_192)->collider_info_0 = collider_info_62;
    (&kernelContext_192)->view_chunks_0 = view_chunks_62;
    (&kernelContext_192)->view_0 = view_62;
    (&kernelContext_192)->objects_0 = objects_62;
    (&kernelContext_192)->shot_bodies_0 = shot_bodies_62;
    (&kernelContext_192)->lines_0 = lines_62;
    (&kernelContext_192)->geometry_0 = geometry_62;
    (&kernelContext_192)->shots_0 = shots_62;
    (&kernelContext_192)->lp_0 = lp_62;
    (&kernelContext_192)->ext_0 = ext_65;
    (&kernelContext_192)->engine_contacts_0 = engine_contacts_62;
    (&kernelContext_192)->crush_0 = crush_62;
    (&kernelContext_192)->crush_rw_0 = crush_rw_62;
    (&kernelContext_192)->crush_tab_0 = crush_tab_62;
    threadgroup array<uint, int(1024)> g_scan_62;
    (&kernelContext_192)->g_scan_0 = &g_scan_62;
    threadgroup array<float, int(64)> g_il_best_62;
    (&kernelContext_192)->g_il_best_0 = &g_il_best_62;
    threadgroup array<float, int(256)> g_gi_x_62;
    (&kernelContext_192)->g_gi_x_0 = &g_gi_x_62;
    threadgroup array<float, int(256)> g_gi_m_62;
    (&kernelContext_192)->g_gi_m_0 = &g_gi_m_62;
    threadgroup array<uint, int(1280)> g_gi_lo_62;
    (&kernelContext_192)->g_gi_lo_0 = &g_gi_lo_62;
    threadgroup array<uint, int(1280)> g_gi_hi_62;
    (&kernelContext_192)->g_gi_hi_0 = &g_gi_hi_62;
    il_strike_0(id_57.x, &kernelContext_192);
    return;
}

[[kernel]] void fr_csl_mark(uint3 id_58 [[thread_position_in_grid]], FractureParams_0 constant* params_63 [[buffer(0)]], atomic<uint> device* atom_63 [[buffer(5)]], uint device* work_63 [[buffer(4)]], uint device* sort_63 [[buffer(11)]], packed_float4 device* loads_63 [[buffer(12)]], packed_float4 device* frames_63 [[buffer(6)]], packed_float4 device* bodies_63 [[buffer(7)]], packed_float4 device* chunks_63 [[buffer(1)]], Record_natural_0 device* manifolds_63 [[buffer(10)]], packed_uint4 device* bonds_63 [[buffer(2)]], uint device* args_63 [[buffer(13)]], uint device* info_63 [[buffer(15)]], ScanParams_0 constant* scan_63 [[buffer(14)]], packed_float4 device* parts_63 [[buffer(3)]], packed_float4 device* colliders_63 [[buffer(8)]], packed_uint4 device* collider_info_63 [[buffer(9)]], packed_float4 device* view_chunks_63 [[buffer(17)]], ViewParams_0 constant* view_63 [[buffer(16)]], packed_float4 device* objects_63 [[buffer(18)]], uint device* shot_bodies_63 [[buffer(20)]], float device* lines_63 [[buffer(19)]], packed_float4 device* geometry_63 [[buffer(21)]], packed_float4 device* shots_63 [[buffer(22)]], packed_float4 device* lp_63 [[buffer(24)]], packed_float4 device* ext_66 [[buffer(23)]], packed_float4 device* engine_contacts_63 [[buffer(25)]], CrushParams_0 constant* crush_63 [[buffer(28)]], packed_float4 device* crush_rw_63 [[buffer(27)]], packed_float4 device* crush_tab_63 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_193;
    (&kernelContext_193)->params_0 = params_63;
    (&kernelContext_193)->atom_0 = atom_63;
    (&kernelContext_193)->work_0 = work_63;
    (&kernelContext_193)->sort_0 = sort_63;
    (&kernelContext_193)->loads_0 = loads_63;
    (&kernelContext_193)->frames_0 = frames_63;
    (&kernelContext_193)->bodies_0 = bodies_63;
    (&kernelContext_193)->chunks_0 = chunks_63;
    (&kernelContext_193)->manifolds_0 = manifolds_63;
    (&kernelContext_193)->bonds_0 = bonds_63;
    (&kernelContext_193)->args_0 = args_63;
    (&kernelContext_193)->info_0 = info_63;
    (&kernelContext_193)->scan_0 = scan_63;
    (&kernelContext_193)->parts_0 = parts_63;
    (&kernelContext_193)->colliders_0 = colliders_63;
    (&kernelContext_193)->collider_info_0 = collider_info_63;
    (&kernelContext_193)->view_chunks_0 = view_chunks_63;
    (&kernelContext_193)->view_0 = view_63;
    (&kernelContext_193)->objects_0 = objects_63;
    (&kernelContext_193)->shot_bodies_0 = shot_bodies_63;
    (&kernelContext_193)->lines_0 = lines_63;
    (&kernelContext_193)->geometry_0 = geometry_63;
    (&kernelContext_193)->shots_0 = shots_63;
    (&kernelContext_193)->lp_0 = lp_63;
    (&kernelContext_193)->ext_0 = ext_66;
    (&kernelContext_193)->engine_contacts_0 = engine_contacts_63;
    (&kernelContext_193)->crush_0 = crush_63;
    (&kernelContext_193)->crush_rw_0 = crush_rw_63;
    (&kernelContext_193)->crush_tab_0 = crush_tab_63;
    threadgroup array<uint, int(1024)> g_scan_63;
    (&kernelContext_193)->g_scan_0 = &g_scan_63;
    threadgroup array<float, int(64)> g_il_best_63;
    (&kernelContext_193)->g_il_best_0 = &g_il_best_63;
    threadgroup array<float, int(256)> g_gi_x_63;
    (&kernelContext_193)->g_gi_x_0 = &g_gi_x_63;
    threadgroup array<float, int(256)> g_gi_m_63;
    (&kernelContext_193)->g_gi_m_0 = &g_gi_m_63;
    threadgroup array<uint, int(1280)> g_gi_lo_63;
    (&kernelContext_193)->g_gi_lo_0 = &g_gi_lo_63;
    threadgroup array<uint, int(1280)> g_gi_hi_63;
    (&kernelContext_193)->g_gi_hi_0 = &g_gi_hi_63;
    il_mark_0(id_58.x, &kernelContext_193);
    return;
}

[[kernel]] void fr_csl_carry(uint3 id_59 [[thread_position_in_grid]], FractureParams_0 constant* params_64 [[buffer(0)]], atomic<uint> device* atom_64 [[buffer(5)]], uint device* work_64 [[buffer(4)]], uint device* sort_64 [[buffer(11)]], packed_float4 device* loads_64 [[buffer(12)]], packed_float4 device* frames_64 [[buffer(6)]], packed_float4 device* bodies_64 [[buffer(7)]], packed_float4 device* chunks_64 [[buffer(1)]], Record_natural_0 device* manifolds_64 [[buffer(10)]], packed_uint4 device* bonds_64 [[buffer(2)]], uint device* args_64 [[buffer(13)]], uint device* info_64 [[buffer(15)]], ScanParams_0 constant* scan_64 [[buffer(14)]], packed_float4 device* parts_64 [[buffer(3)]], packed_float4 device* colliders_64 [[buffer(8)]], packed_uint4 device* collider_info_64 [[buffer(9)]], packed_float4 device* view_chunks_64 [[buffer(17)]], ViewParams_0 constant* view_64 [[buffer(16)]], packed_float4 device* objects_64 [[buffer(18)]], uint device* shot_bodies_64 [[buffer(20)]], float device* lines_64 [[buffer(19)]], packed_float4 device* geometry_64 [[buffer(21)]], packed_float4 device* shots_64 [[buffer(22)]], packed_float4 device* lp_64 [[buffer(24)]], packed_float4 device* ext_67 [[buffer(23)]], packed_float4 device* engine_contacts_64 [[buffer(25)]], CrushParams_0 constant* crush_64 [[buffer(28)]], packed_float4 device* crush_rw_64 [[buffer(27)]], packed_float4 device* crush_tab_64 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_194;
    (&kernelContext_194)->params_0 = params_64;
    (&kernelContext_194)->atom_0 = atom_64;
    (&kernelContext_194)->work_0 = work_64;
    (&kernelContext_194)->sort_0 = sort_64;
    (&kernelContext_194)->loads_0 = loads_64;
    (&kernelContext_194)->frames_0 = frames_64;
    (&kernelContext_194)->bodies_0 = bodies_64;
    (&kernelContext_194)->chunks_0 = chunks_64;
    (&kernelContext_194)->manifolds_0 = manifolds_64;
    (&kernelContext_194)->bonds_0 = bonds_64;
    (&kernelContext_194)->args_0 = args_64;
    (&kernelContext_194)->info_0 = info_64;
    (&kernelContext_194)->scan_0 = scan_64;
    (&kernelContext_194)->parts_0 = parts_64;
    (&kernelContext_194)->colliders_0 = colliders_64;
    (&kernelContext_194)->collider_info_0 = collider_info_64;
    (&kernelContext_194)->view_chunks_0 = view_chunks_64;
    (&kernelContext_194)->view_0 = view_64;
    (&kernelContext_194)->objects_0 = objects_64;
    (&kernelContext_194)->shot_bodies_0 = shot_bodies_64;
    (&kernelContext_194)->lines_0 = lines_64;
    (&kernelContext_194)->geometry_0 = geometry_64;
    (&kernelContext_194)->shots_0 = shots_64;
    (&kernelContext_194)->lp_0 = lp_64;
    (&kernelContext_194)->ext_0 = ext_67;
    (&kernelContext_194)->engine_contacts_0 = engine_contacts_64;
    (&kernelContext_194)->crush_0 = crush_64;
    (&kernelContext_194)->crush_rw_0 = crush_rw_64;
    (&kernelContext_194)->crush_tab_0 = crush_tab_64;
    threadgroup array<uint, int(1024)> g_scan_64;
    (&kernelContext_194)->g_scan_0 = &g_scan_64;
    threadgroup array<float, int(64)> g_il_best_64;
    (&kernelContext_194)->g_il_best_0 = &g_il_best_64;
    threadgroup array<float, int(256)> g_gi_x_64;
    (&kernelContext_194)->g_gi_x_0 = &g_gi_x_64;
    threadgroup array<float, int(256)> g_gi_m_64;
    (&kernelContext_194)->g_gi_m_0 = &g_gi_m_64;
    threadgroup array<uint, int(1280)> g_gi_lo_64;
    (&kernelContext_194)->g_gi_lo_0 = &g_gi_lo_64;
    threadgroup array<uint, int(1280)> g_gi_hi_64;
    (&kernelContext_194)->g_gi_hi_0 = &g_gi_hi_64;
    il_carry_0(id_59.x, &kernelContext_194);
    return;
}

[[kernel]] void fr_csl_breaks(uint3 id_60 [[thread_position_in_grid]], FractureParams_0 constant* params_65 [[buffer(0)]], atomic<uint> device* atom_65 [[buffer(5)]], uint device* work_65 [[buffer(4)]], uint device* sort_65 [[buffer(11)]], packed_float4 device* loads_65 [[buffer(12)]], packed_float4 device* frames_65 [[buffer(6)]], packed_float4 device* bodies_65 [[buffer(7)]], packed_float4 device* chunks_65 [[buffer(1)]], Record_natural_0 device* manifolds_65 [[buffer(10)]], packed_uint4 device* bonds_65 [[buffer(2)]], uint device* args_65 [[buffer(13)]], uint device* info_65 [[buffer(15)]], ScanParams_0 constant* scan_65 [[buffer(14)]], packed_float4 device* parts_65 [[buffer(3)]], packed_float4 device* colliders_65 [[buffer(8)]], packed_uint4 device* collider_info_65 [[buffer(9)]], packed_float4 device* view_chunks_65 [[buffer(17)]], ViewParams_0 constant* view_65 [[buffer(16)]], packed_float4 device* objects_65 [[buffer(18)]], uint device* shot_bodies_65 [[buffer(20)]], float device* lines_65 [[buffer(19)]], packed_float4 device* geometry_65 [[buffer(21)]], packed_float4 device* shots_65 [[buffer(22)]], packed_float4 device* lp_65 [[buffer(24)]], packed_float4 device* ext_68 [[buffer(23)]], packed_float4 device* engine_contacts_65 [[buffer(25)]], CrushParams_0 constant* crush_65 [[buffer(28)]], packed_float4 device* crush_rw_65 [[buffer(27)]], packed_float4 device* crush_tab_65 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_195;
    (&kernelContext_195)->params_0 = params_65;
    (&kernelContext_195)->atom_0 = atom_65;
    (&kernelContext_195)->work_0 = work_65;
    (&kernelContext_195)->sort_0 = sort_65;
    (&kernelContext_195)->loads_0 = loads_65;
    (&kernelContext_195)->frames_0 = frames_65;
    (&kernelContext_195)->bodies_0 = bodies_65;
    (&kernelContext_195)->chunks_0 = chunks_65;
    (&kernelContext_195)->manifolds_0 = manifolds_65;
    (&kernelContext_195)->bonds_0 = bonds_65;
    (&kernelContext_195)->args_0 = args_65;
    (&kernelContext_195)->info_0 = info_65;
    (&kernelContext_195)->scan_0 = scan_65;
    (&kernelContext_195)->parts_0 = parts_65;
    (&kernelContext_195)->colliders_0 = colliders_65;
    (&kernelContext_195)->collider_info_0 = collider_info_65;
    (&kernelContext_195)->view_chunks_0 = view_chunks_65;
    (&kernelContext_195)->view_0 = view_65;
    (&kernelContext_195)->objects_0 = objects_65;
    (&kernelContext_195)->shot_bodies_0 = shot_bodies_65;
    (&kernelContext_195)->lines_0 = lines_65;
    (&kernelContext_195)->geometry_0 = geometry_65;
    (&kernelContext_195)->shots_0 = shots_65;
    (&kernelContext_195)->lp_0 = lp_65;
    (&kernelContext_195)->ext_0 = ext_68;
    (&kernelContext_195)->engine_contacts_0 = engine_contacts_65;
    (&kernelContext_195)->crush_0 = crush_65;
    (&kernelContext_195)->crush_rw_0 = crush_rw_65;
    (&kernelContext_195)->crush_tab_0 = crush_tab_65;
    threadgroup array<uint, int(1024)> g_scan_65;
    (&kernelContext_195)->g_scan_0 = &g_scan_65;
    threadgroup array<float, int(64)> g_il_best_65;
    (&kernelContext_195)->g_il_best_0 = &g_il_best_65;
    threadgroup array<float, int(256)> g_gi_x_65;
    (&kernelContext_195)->g_gi_x_0 = &g_gi_x_65;
    threadgroup array<float, int(256)> g_gi_m_65;
    (&kernelContext_195)->g_gi_m_0 = &g_gi_m_65;
    threadgroup array<uint, int(1280)> g_gi_lo_65;
    (&kernelContext_195)->g_gi_lo_0 = &g_gi_lo_65;
    threadgroup array<uint, int(1280)> g_gi_hi_65;
    (&kernelContext_195)->g_gi_hi_0 = &g_gi_hi_65;
    il_breaks_0(id_60.x, &kernelContext_195);
    return;
}

[[kernel]] void fr_cs_begin(uint3 id_61 [[thread_position_in_grid]], FractureParams_0 constant* params_66 [[buffer(0)]], atomic<uint> device* atom_66 [[buffer(5)]], uint device* work_66 [[buffer(4)]], uint device* sort_66 [[buffer(11)]], packed_float4 device* loads_66 [[buffer(12)]], packed_float4 device* frames_66 [[buffer(6)]], packed_float4 device* bodies_66 [[buffer(7)]], packed_float4 device* chunks_66 [[buffer(1)]], Record_natural_0 device* manifolds_66 [[buffer(10)]], packed_uint4 device* bonds_66 [[buffer(2)]], uint device* args_66 [[buffer(13)]], uint device* info_66 [[buffer(15)]], ScanParams_0 constant* scan_66 [[buffer(14)]], packed_float4 device* parts_66 [[buffer(3)]], packed_float4 device* colliders_66 [[buffer(8)]], packed_uint4 device* collider_info_66 [[buffer(9)]], packed_float4 device* view_chunks_66 [[buffer(17)]], ViewParams_0 constant* view_66 [[buffer(16)]], packed_float4 device* objects_66 [[buffer(18)]], uint device* shot_bodies_66 [[buffer(20)]], float device* lines_66 [[buffer(19)]], packed_float4 device* geometry_66 [[buffer(21)]], packed_float4 device* shots_66 [[buffer(22)]], packed_float4 device* lp_66 [[buffer(24)]], packed_float4 device* ext_69 [[buffer(23)]], packed_float4 device* engine_contacts_66 [[buffer(25)]], CrushParams_0 constant* crush_66 [[buffer(28)]], packed_float4 device* crush_rw_66 [[buffer(27)]], packed_float4 device* crush_tab_66 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_196;
    (&kernelContext_196)->params_0 = params_66;
    (&kernelContext_196)->atom_0 = atom_66;
    (&kernelContext_196)->work_0 = work_66;
    (&kernelContext_196)->sort_0 = sort_66;
    (&kernelContext_196)->loads_0 = loads_66;
    (&kernelContext_196)->frames_0 = frames_66;
    (&kernelContext_196)->bodies_0 = bodies_66;
    (&kernelContext_196)->chunks_0 = chunks_66;
    (&kernelContext_196)->manifolds_0 = manifolds_66;
    (&kernelContext_196)->bonds_0 = bonds_66;
    (&kernelContext_196)->args_0 = args_66;
    (&kernelContext_196)->info_0 = info_66;
    (&kernelContext_196)->scan_0 = scan_66;
    (&kernelContext_196)->parts_0 = parts_66;
    (&kernelContext_196)->colliders_0 = colliders_66;
    (&kernelContext_196)->collider_info_0 = collider_info_66;
    (&kernelContext_196)->view_chunks_0 = view_chunks_66;
    (&kernelContext_196)->view_0 = view_66;
    (&kernelContext_196)->objects_0 = objects_66;
    (&kernelContext_196)->shot_bodies_0 = shot_bodies_66;
    (&kernelContext_196)->lines_0 = lines_66;
    (&kernelContext_196)->geometry_0 = geometry_66;
    (&kernelContext_196)->shots_0 = shots_66;
    (&kernelContext_196)->lp_0 = lp_66;
    (&kernelContext_196)->ext_0 = ext_69;
    (&kernelContext_196)->engine_contacts_0 = engine_contacts_66;
    (&kernelContext_196)->crush_0 = crush_66;
    (&kernelContext_196)->crush_rw_0 = crush_rw_66;
    (&kernelContext_196)->crush_tab_0 = crush_tab_66;
    threadgroup array<uint, int(1024)> g_scan_66;
    (&kernelContext_196)->g_scan_0 = &g_scan_66;
    threadgroup array<float, int(64)> g_il_best_66;
    (&kernelContext_196)->g_il_best_0 = &g_il_best_66;
    threadgroup array<float, int(256)> g_gi_x_66;
    (&kernelContext_196)->g_gi_x_0 = &g_gi_x_66;
    threadgroup array<float, int(256)> g_gi_m_66;
    (&kernelContext_196)->g_gi_m_0 = &g_gi_m_66;
    threadgroup array<uint, int(1280)> g_gi_lo_66;
    (&kernelContext_196)->g_gi_lo_0 = &g_gi_lo_66;
    threadgroup array<uint, int(1280)> g_gi_hi_66;
    (&kernelContext_196)->g_gi_hi_0 = &g_gi_hi_66;
    uint _S1358 = a_counters_1(&kernelContext_196);
    atomic_store_explicit((&kernelContext_196)->atom_0+(_S1358 + 18U), 0U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_196)->atom_0+(_S1358 + 19U), 0U, memory_order_relaxed);
    uint _S1359 = a_il_cursor_1(&kernelContext_196);
    atomic_store_explicit((&kernelContext_196)->atom_0+_S1359, 0U, memory_order_relaxed);
    uint _S1360 = cs_rows_0(&kernelContext_196);
    uint _S1361 = groups_of_0(_S1360, 64U);
    set_args_0(7U, _S1361, &kernelContext_196);
    return;
}

[[kernel]] void fr_cs_contacts(uint3 id_62 [[thread_position_in_grid]], FractureParams_0 constant* params_67 [[buffer(0)]], atomic<uint> device* atom_67 [[buffer(5)]], uint device* work_67 [[buffer(4)]], uint device* sort_67 [[buffer(11)]], packed_float4 device* loads_67 [[buffer(12)]], packed_float4 device* frames_67 [[buffer(6)]], packed_float4 device* bodies_67 [[buffer(7)]], packed_float4 device* chunks_67 [[buffer(1)]], Record_natural_0 device* manifolds_67 [[buffer(10)]], packed_uint4 device* bonds_67 [[buffer(2)]], uint device* args_67 [[buffer(13)]], uint device* info_67 [[buffer(15)]], ScanParams_0 constant* scan_67 [[buffer(14)]], packed_float4 device* parts_67 [[buffer(3)]], packed_float4 device* colliders_67 [[buffer(8)]], packed_uint4 device* collider_info_67 [[buffer(9)]], packed_float4 device* view_chunks_67 [[buffer(17)]], ViewParams_0 constant* view_67 [[buffer(16)]], packed_float4 device* objects_67 [[buffer(18)]], uint device* shot_bodies_67 [[buffer(20)]], float device* lines_67 [[buffer(19)]], packed_float4 device* geometry_67 [[buffer(21)]], packed_float4 device* shots_67 [[buffer(22)]], packed_float4 device* lp_67 [[buffer(24)]], packed_float4 device* ext_70 [[buffer(23)]], packed_float4 device* engine_contacts_67 [[buffer(25)]], CrushParams_0 constant* crush_67 [[buffer(28)]], packed_float4 device* crush_rw_67 [[buffer(27)]], packed_float4 device* crush_tab_67 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_197;
    (&kernelContext_197)->params_0 = params_67;
    (&kernelContext_197)->atom_0 = atom_67;
    (&kernelContext_197)->work_0 = work_67;
    (&kernelContext_197)->sort_0 = sort_67;
    (&kernelContext_197)->loads_0 = loads_67;
    (&kernelContext_197)->frames_0 = frames_67;
    (&kernelContext_197)->bodies_0 = bodies_67;
    (&kernelContext_197)->chunks_0 = chunks_67;
    (&kernelContext_197)->manifolds_0 = manifolds_67;
    (&kernelContext_197)->bonds_0 = bonds_67;
    (&kernelContext_197)->args_0 = args_67;
    (&kernelContext_197)->info_0 = info_67;
    (&kernelContext_197)->scan_0 = scan_67;
    (&kernelContext_197)->parts_0 = parts_67;
    (&kernelContext_197)->colliders_0 = colliders_67;
    (&kernelContext_197)->collider_info_0 = collider_info_67;
    (&kernelContext_197)->view_chunks_0 = view_chunks_67;
    (&kernelContext_197)->view_0 = view_67;
    (&kernelContext_197)->objects_0 = objects_67;
    (&kernelContext_197)->shot_bodies_0 = shot_bodies_67;
    (&kernelContext_197)->lines_0 = lines_67;
    (&kernelContext_197)->geometry_0 = geometry_67;
    (&kernelContext_197)->shots_0 = shots_67;
    (&kernelContext_197)->lp_0 = lp_67;
    (&kernelContext_197)->ext_0 = ext_70;
    (&kernelContext_197)->engine_contacts_0 = engine_contacts_67;
    (&kernelContext_197)->crush_0 = crush_67;
    (&kernelContext_197)->crush_rw_0 = crush_rw_67;
    (&kernelContext_197)->crush_tab_0 = crush_tab_67;
    threadgroup array<uint, int(1024)> g_scan_67;
    (&kernelContext_197)->g_scan_0 = &g_scan_67;
    threadgroup array<float, int(64)> g_il_best_67;
    (&kernelContext_197)->g_il_best_0 = &g_il_best_67;
    threadgroup array<float, int(256)> g_gi_x_67;
    (&kernelContext_197)->g_gi_x_0 = &g_gi_x_67;
    threadgroup array<float, int(256)> g_gi_m_67;
    (&kernelContext_197)->g_gi_m_0 = &g_gi_m_67;
    threadgroup array<uint, int(1280)> g_gi_lo_67;
    (&kernelContext_197)->g_gi_lo_0 = &g_gi_lo_67;
    threadgroup array<uint, int(1280)> g_gi_hi_67;
    (&kernelContext_197)->g_gi_hi_0 = &g_gi_hi_67;
    uint r_26 = id_62.x;
    uint _S1362 = cs_rows_0(&kernelContext_197);
    if(r_26 >= _S1362)
    {
        return;
    }
    uint side_6 = 0U;
    for(;;)
    {
        if(side_6 < 2U)
        {
        }
        else
        {
            break;
        }
        thread uint k_50;
        thread uint s_20;
        thread uint ob_5;
        thread uint co_5;
        thread float3 p_20;
        thread float3 u_10;
        thread float v_16;
        thread float m_eff_7;
        thread float t_in_8;
        bool _S1363 = cs_side_0(r_26, side_6, &k_50, &s_20, &ob_5, &co_5, &p_20, &u_10, &v_16, &m_eff_7, &t_in_8, &kernelContext_197);
        if(_S1363)
        {
            uint _S1364 = a_cs_0(s_20, &kernelContext_197);
            uint _S1365 = atomic_fetch_max_explicit((&kernelContext_197)->atom_0+_S1364, (as_type<uint>((m_eff_7 * v_16))), memory_order_relaxed);
            uint _S1366 = a_cs_0(s_20, &kernelContext_197);
            uint _S1367 = atomic_exchange_explicit((&kernelContext_197)->atom_0+(_S1366 + 8U), 1U, memory_order_relaxed);
            if(_S1367 == 0U)
            {
                uint _S1368 = w_cs_bodies_0(&kernelContext_197);
                uint _S1369 = a_counters_1(&kernelContext_197);
                uint _S1370 = atomic_fetch_add_explicit((&kernelContext_197)->atom_0+(_S1369 + 18U), 1U, memory_order_relaxed);
                *((&kernelContext_197)->work_0+(_S1368 + _S1370)) = s_20;
            }
        }
        side_6 = side_6 + 1U;
    }
    return;
}

[[kernel]] void fr_cs_gate(uint3 id_63 [[thread_position_in_grid]], FractureParams_0 constant* params_68 [[buffer(0)]], atomic<uint> device* atom_68 [[buffer(5)]], uint device* work_68 [[buffer(4)]], uint device* sort_68 [[buffer(11)]], packed_float4 device* loads_68 [[buffer(12)]], packed_float4 device* frames_68 [[buffer(6)]], packed_float4 device* bodies_68 [[buffer(7)]], packed_float4 device* chunks_68 [[buffer(1)]], Record_natural_0 device* manifolds_68 [[buffer(10)]], packed_uint4 device* bonds_68 [[buffer(2)]], uint device* args_68 [[buffer(13)]], uint device* info_68 [[buffer(15)]], ScanParams_0 constant* scan_68 [[buffer(14)]], packed_float4 device* parts_68 [[buffer(3)]], packed_float4 device* colliders_68 [[buffer(8)]], packed_uint4 device* collider_info_68 [[buffer(9)]], packed_float4 device* view_chunks_68 [[buffer(17)]], ViewParams_0 constant* view_68 [[buffer(16)]], packed_float4 device* objects_68 [[buffer(18)]], uint device* shot_bodies_68 [[buffer(20)]], float device* lines_68 [[buffer(19)]], packed_float4 device* geometry_68 [[buffer(21)]], packed_float4 device* shots_68 [[buffer(22)]], packed_float4 device* lp_68 [[buffer(24)]], packed_float4 device* ext_71 [[buffer(23)]], packed_float4 device* engine_contacts_68 [[buffer(25)]], CrushParams_0 constant* crush_68 [[buffer(28)]], packed_float4 device* crush_rw_68 [[buffer(27)]], packed_float4 device* crush_tab_68 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_198;
    (&kernelContext_198)->params_0 = params_68;
    (&kernelContext_198)->atom_0 = atom_68;
    (&kernelContext_198)->work_0 = work_68;
    (&kernelContext_198)->sort_0 = sort_68;
    (&kernelContext_198)->loads_0 = loads_68;
    (&kernelContext_198)->frames_0 = frames_68;
    (&kernelContext_198)->bodies_0 = bodies_68;
    (&kernelContext_198)->chunks_0 = chunks_68;
    (&kernelContext_198)->manifolds_0 = manifolds_68;
    (&kernelContext_198)->bonds_0 = bonds_68;
    (&kernelContext_198)->args_0 = args_68;
    (&kernelContext_198)->info_0 = info_68;
    (&kernelContext_198)->scan_0 = scan_68;
    (&kernelContext_198)->parts_0 = parts_68;
    (&kernelContext_198)->colliders_0 = colliders_68;
    (&kernelContext_198)->collider_info_0 = collider_info_68;
    (&kernelContext_198)->view_chunks_0 = view_chunks_68;
    (&kernelContext_198)->view_0 = view_68;
    (&kernelContext_198)->objects_0 = objects_68;
    (&kernelContext_198)->shot_bodies_0 = shot_bodies_68;
    (&kernelContext_198)->lines_0 = lines_68;
    (&kernelContext_198)->geometry_0 = geometry_68;
    (&kernelContext_198)->shots_0 = shots_68;
    (&kernelContext_198)->lp_0 = lp_68;
    (&kernelContext_198)->ext_0 = ext_71;
    (&kernelContext_198)->engine_contacts_0 = engine_contacts_68;
    (&kernelContext_198)->crush_0 = crush_68;
    (&kernelContext_198)->crush_rw_0 = crush_rw_68;
    (&kernelContext_198)->crush_tab_0 = crush_tab_68;
    threadgroup array<uint, int(1024)> g_scan_68;
    (&kernelContext_198)->g_scan_0 = &g_scan_68;
    threadgroup array<float, int(64)> g_il_best_68;
    (&kernelContext_198)->g_il_best_0 = &g_il_best_68;
    threadgroup array<float, int(256)> g_gi_x_68;
    (&kernelContext_198)->g_gi_x_0 = &g_gi_x_68;
    threadgroup array<float, int(256)> g_gi_m_68;
    (&kernelContext_198)->g_gi_m_0 = &g_gi_m_68;
    threadgroup array<uint, int(1280)> g_gi_lo_68;
    (&kernelContext_198)->g_gi_lo_0 = &g_gi_lo_68;
    threadgroup array<uint, int(1280)> g_gi_hi_68;
    (&kernelContext_198)->g_gi_hi_0 = &g_gi_hi_68;
    uint _S1371 = a_counters_1(&kernelContext_198);
    uint struck_1 = atomic_load_explicit((&kernelContext_198)->atom_0+(_S1371 + 18U), memory_order_relaxed);
    bool any_0 = struck_1 > 0U;
    uint _S1372;
    if(any_0)
    {
        uint _S1373 = cs_rows_0(&kernelContext_198);
        uint _S1374 = groups_of_0(_S1373, 64U);
        _S1372 = _S1374;
    }
    else
    {
        _S1372 = 0U;
    }
    set_args_0(8U, _S1372, &kernelContext_198);
    uint _S1375 = groups_of_0(struck_1, 64U);
    set_args_0(9U, _S1375, &kernelContext_198);
    set_args_0(6U, struck_1, &kernelContext_198);
    if(any_0)
    {
        uint _S1376 = groups_of_0((&kernelContext_198)->params_0->chunk_count_0, 64U);
        _S1372 = _S1376;
    }
    else
    {
        _S1372 = 0U;
    }
    set_args_0(10U, _S1372, &kernelContext_198);
    if(any_0)
    {
        uint _S1377 = groups_of_0((&kernelContext_198)->params_0->bond_count_0, 64U);
        _S1372 = _S1377;
    }
    else
    {
        _S1372 = 0U;
    }
    set_args_0(11U, _S1372, &kernelContext_198);
    if(any_0)
    {
        uint _S1378 = groups_of_0((&kernelContext_198)->params_0->body_count_0, 64U);
        _S1372 = _S1378;
    }
    else
    {
        _S1372 = 0U;
    }
    set_args_0(12U, _S1372, &kernelContext_198);
    return;
}

[[kernel]] void fr_cs_pick_a(uint3 id_64 [[thread_position_in_grid]], FractureParams_0 constant* params_69 [[buffer(0)]], atomic<uint> device* atom_69 [[buffer(5)]], uint device* work_69 [[buffer(4)]], uint device* sort_69 [[buffer(11)]], packed_float4 device* loads_69 [[buffer(12)]], packed_float4 device* frames_69 [[buffer(6)]], packed_float4 device* bodies_69 [[buffer(7)]], packed_float4 device* chunks_69 [[buffer(1)]], Record_natural_0 device* manifolds_69 [[buffer(10)]], packed_uint4 device* bonds_69 [[buffer(2)]], uint device* args_69 [[buffer(13)]], uint device* info_69 [[buffer(15)]], ScanParams_0 constant* scan_69 [[buffer(14)]], packed_float4 device* parts_69 [[buffer(3)]], packed_float4 device* colliders_69 [[buffer(8)]], packed_uint4 device* collider_info_69 [[buffer(9)]], packed_float4 device* view_chunks_69 [[buffer(17)]], ViewParams_0 constant* view_69 [[buffer(16)]], packed_float4 device* objects_69 [[buffer(18)]], uint device* shot_bodies_69 [[buffer(20)]], float device* lines_69 [[buffer(19)]], packed_float4 device* geometry_69 [[buffer(21)]], packed_float4 device* shots_69 [[buffer(22)]], packed_float4 device* lp_69 [[buffer(24)]], packed_float4 device* ext_72 [[buffer(23)]], packed_float4 device* engine_contacts_69 [[buffer(25)]], CrushParams_0 constant* crush_69 [[buffer(28)]], packed_float4 device* crush_rw_69 [[buffer(27)]], packed_float4 device* crush_tab_69 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_199;
    (&kernelContext_199)->params_0 = params_69;
    (&kernelContext_199)->atom_0 = atom_69;
    (&kernelContext_199)->work_0 = work_69;
    (&kernelContext_199)->sort_0 = sort_69;
    (&kernelContext_199)->loads_0 = loads_69;
    (&kernelContext_199)->frames_0 = frames_69;
    (&kernelContext_199)->bodies_0 = bodies_69;
    (&kernelContext_199)->chunks_0 = chunks_69;
    (&kernelContext_199)->manifolds_0 = manifolds_69;
    (&kernelContext_199)->bonds_0 = bonds_69;
    (&kernelContext_199)->args_0 = args_69;
    (&kernelContext_199)->info_0 = info_69;
    (&kernelContext_199)->scan_0 = scan_69;
    (&kernelContext_199)->parts_0 = parts_69;
    (&kernelContext_199)->colliders_0 = colliders_69;
    (&kernelContext_199)->collider_info_0 = collider_info_69;
    (&kernelContext_199)->view_chunks_0 = view_chunks_69;
    (&kernelContext_199)->view_0 = view_69;
    (&kernelContext_199)->objects_0 = objects_69;
    (&kernelContext_199)->shot_bodies_0 = shot_bodies_69;
    (&kernelContext_199)->lines_0 = lines_69;
    (&kernelContext_199)->geometry_0 = geometry_69;
    (&kernelContext_199)->shots_0 = shots_69;
    (&kernelContext_199)->lp_0 = lp_69;
    (&kernelContext_199)->ext_0 = ext_72;
    (&kernelContext_199)->engine_contacts_0 = engine_contacts_69;
    (&kernelContext_199)->crush_0 = crush_69;
    (&kernelContext_199)->crush_rw_0 = crush_rw_69;
    (&kernelContext_199)->crush_tab_0 = crush_tab_69;
    threadgroup array<uint, int(1024)> g_scan_69;
    (&kernelContext_199)->g_scan_0 = &g_scan_69;
    threadgroup array<float, int(64)> g_il_best_69;
    (&kernelContext_199)->g_il_best_0 = &g_il_best_69;
    threadgroup array<float, int(256)> g_gi_x_69;
    (&kernelContext_199)->g_gi_x_0 = &g_gi_x_69;
    threadgroup array<float, int(256)> g_gi_m_69;
    (&kernelContext_199)->g_gi_m_0 = &g_gi_m_69;
    threadgroup array<uint, int(1280)> g_gi_lo_69;
    (&kernelContext_199)->g_gi_lo_0 = &g_gi_lo_69;
    threadgroup array<uint, int(1280)> g_gi_hi_69;
    (&kernelContext_199)->g_gi_hi_0 = &g_gi_hi_69;
    cs_pick_3(id_64.x, &kernelContext_199);
    return;
}

[[kernel]] void fr_cs_pick_b(uint3 id_65 [[thread_position_in_grid]], FractureParams_0 constant* params_70 [[buffer(0)]], atomic<uint> device* atom_70 [[buffer(5)]], uint device* work_70 [[buffer(4)]], uint device* sort_70 [[buffer(11)]], packed_float4 device* loads_70 [[buffer(12)]], packed_float4 device* frames_70 [[buffer(6)]], packed_float4 device* bodies_70 [[buffer(7)]], packed_float4 device* chunks_70 [[buffer(1)]], Record_natural_0 device* manifolds_70 [[buffer(10)]], packed_uint4 device* bonds_70 [[buffer(2)]], uint device* args_70 [[buffer(13)]], uint device* info_70 [[buffer(15)]], ScanParams_0 constant* scan_70 [[buffer(14)]], packed_float4 device* parts_70 [[buffer(3)]], packed_float4 device* colliders_70 [[buffer(8)]], packed_uint4 device* collider_info_70 [[buffer(9)]], packed_float4 device* view_chunks_70 [[buffer(17)]], ViewParams_0 constant* view_70 [[buffer(16)]], packed_float4 device* objects_70 [[buffer(18)]], uint device* shot_bodies_70 [[buffer(20)]], float device* lines_70 [[buffer(19)]], packed_float4 device* geometry_70 [[buffer(21)]], packed_float4 device* shots_70 [[buffer(22)]], packed_float4 device* lp_70 [[buffer(24)]], packed_float4 device* ext_73 [[buffer(23)]], packed_float4 device* engine_contacts_70 [[buffer(25)]], CrushParams_0 constant* crush_70 [[buffer(28)]], packed_float4 device* crush_rw_70 [[buffer(27)]], packed_float4 device* crush_tab_70 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_200;
    (&kernelContext_200)->params_0 = params_70;
    (&kernelContext_200)->atom_0 = atom_70;
    (&kernelContext_200)->work_0 = work_70;
    (&kernelContext_200)->sort_0 = sort_70;
    (&kernelContext_200)->loads_0 = loads_70;
    (&kernelContext_200)->frames_0 = frames_70;
    (&kernelContext_200)->bodies_0 = bodies_70;
    (&kernelContext_200)->chunks_0 = chunks_70;
    (&kernelContext_200)->manifolds_0 = manifolds_70;
    (&kernelContext_200)->bonds_0 = bonds_70;
    (&kernelContext_200)->args_0 = args_70;
    (&kernelContext_200)->info_0 = info_70;
    (&kernelContext_200)->scan_0 = scan_70;
    (&kernelContext_200)->parts_0 = parts_70;
    (&kernelContext_200)->colliders_0 = colliders_70;
    (&kernelContext_200)->collider_info_0 = collider_info_70;
    (&kernelContext_200)->view_chunks_0 = view_chunks_70;
    (&kernelContext_200)->view_0 = view_70;
    (&kernelContext_200)->objects_0 = objects_70;
    (&kernelContext_200)->shot_bodies_0 = shot_bodies_70;
    (&kernelContext_200)->lines_0 = lines_70;
    (&kernelContext_200)->geometry_0 = geometry_70;
    (&kernelContext_200)->shots_0 = shots_70;
    (&kernelContext_200)->lp_0 = lp_70;
    (&kernelContext_200)->ext_0 = ext_73;
    (&kernelContext_200)->engine_contacts_0 = engine_contacts_70;
    (&kernelContext_200)->crush_0 = crush_70;
    (&kernelContext_200)->crush_rw_0 = crush_rw_70;
    (&kernelContext_200)->crush_tab_0 = crush_tab_70;
    threadgroup array<uint, int(1024)> g_scan_70;
    (&kernelContext_200)->g_scan_0 = &g_scan_70;
    threadgroup array<float, int(64)> g_il_best_70;
    (&kernelContext_200)->g_il_best_0 = &g_il_best_70;
    threadgroup array<float, int(256)> g_gi_x_70;
    (&kernelContext_200)->g_gi_x_0 = &g_gi_x_70;
    threadgroup array<float, int(256)> g_gi_m_70;
    (&kernelContext_200)->g_gi_m_0 = &g_gi_m_70;
    threadgroup array<uint, int(1280)> g_gi_lo_70;
    (&kernelContext_200)->g_gi_lo_0 = &g_gi_lo_70;
    threadgroup array<uint, int(1280)> g_gi_hi_70;
    (&kernelContext_200)->g_gi_hi_0 = &g_gi_hi_70;
    cs_pick_2(id_65.x, &kernelContext_200);
    return;
}

[[kernel]] void fr_cs_pick_c(uint3 id_66 [[thread_position_in_grid]], FractureParams_0 constant* params_71 [[buffer(0)]], atomic<uint> device* atom_71 [[buffer(5)]], uint device* work_71 [[buffer(4)]], uint device* sort_71 [[buffer(11)]], packed_float4 device* loads_71 [[buffer(12)]], packed_float4 device* frames_71 [[buffer(6)]], packed_float4 device* bodies_71 [[buffer(7)]], packed_float4 device* chunks_71 [[buffer(1)]], Record_natural_0 device* manifolds_71 [[buffer(10)]], packed_uint4 device* bonds_71 [[buffer(2)]], uint device* args_71 [[buffer(13)]], uint device* info_71 [[buffer(15)]], ScanParams_0 constant* scan_71 [[buffer(14)]], packed_float4 device* parts_71 [[buffer(3)]], packed_float4 device* colliders_71 [[buffer(8)]], packed_uint4 device* collider_info_71 [[buffer(9)]], packed_float4 device* view_chunks_71 [[buffer(17)]], ViewParams_0 constant* view_71 [[buffer(16)]], packed_float4 device* objects_71 [[buffer(18)]], uint device* shot_bodies_71 [[buffer(20)]], float device* lines_71 [[buffer(19)]], packed_float4 device* geometry_71 [[buffer(21)]], packed_float4 device* shots_71 [[buffer(22)]], packed_float4 device* lp_71 [[buffer(24)]], packed_float4 device* ext_74 [[buffer(23)]], packed_float4 device* engine_contacts_71 [[buffer(25)]], CrushParams_0 constant* crush_71 [[buffer(28)]], packed_float4 device* crush_rw_71 [[buffer(27)]], packed_float4 device* crush_tab_71 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_201;
    (&kernelContext_201)->params_0 = params_71;
    (&kernelContext_201)->atom_0 = atom_71;
    (&kernelContext_201)->work_0 = work_71;
    (&kernelContext_201)->sort_0 = sort_71;
    (&kernelContext_201)->loads_0 = loads_71;
    (&kernelContext_201)->frames_0 = frames_71;
    (&kernelContext_201)->bodies_0 = bodies_71;
    (&kernelContext_201)->chunks_0 = chunks_71;
    (&kernelContext_201)->manifolds_0 = manifolds_71;
    (&kernelContext_201)->bonds_0 = bonds_71;
    (&kernelContext_201)->args_0 = args_71;
    (&kernelContext_201)->info_0 = info_71;
    (&kernelContext_201)->scan_0 = scan_71;
    (&kernelContext_201)->parts_0 = parts_71;
    (&kernelContext_201)->colliders_0 = colliders_71;
    (&kernelContext_201)->collider_info_0 = collider_info_71;
    (&kernelContext_201)->view_chunks_0 = view_chunks_71;
    (&kernelContext_201)->view_0 = view_71;
    (&kernelContext_201)->objects_0 = objects_71;
    (&kernelContext_201)->shot_bodies_0 = shot_bodies_71;
    (&kernelContext_201)->lines_0 = lines_71;
    (&kernelContext_201)->geometry_0 = geometry_71;
    (&kernelContext_201)->shots_0 = shots_71;
    (&kernelContext_201)->lp_0 = lp_71;
    (&kernelContext_201)->ext_0 = ext_74;
    (&kernelContext_201)->engine_contacts_0 = engine_contacts_71;
    (&kernelContext_201)->crush_0 = crush_71;
    (&kernelContext_201)->crush_rw_0 = crush_rw_71;
    (&kernelContext_201)->crush_tab_0 = crush_tab_71;
    threadgroup array<uint, int(1024)> g_scan_71;
    (&kernelContext_201)->g_scan_0 = &g_scan_71;
    threadgroup array<float, int(64)> g_il_best_71;
    (&kernelContext_201)->g_il_best_0 = &g_il_best_71;
    threadgroup array<float, int(256)> g_gi_x_71;
    (&kernelContext_201)->g_gi_x_0 = &g_gi_x_71;
    threadgroup array<float, int(256)> g_gi_m_71;
    (&kernelContext_201)->g_gi_m_0 = &g_gi_m_71;
    threadgroup array<uint, int(1280)> g_gi_lo_71;
    (&kernelContext_201)->g_gi_lo_0 = &g_gi_lo_71;
    threadgroup array<uint, int(1280)> g_gi_hi_71;
    (&kernelContext_201)->g_gi_hi_0 = &g_gi_hi_71;
    cs_pick_1(id_66.x, &kernelContext_201);
    return;
}

[[kernel]] void fr_cs_pick_d(uint3 id_67 [[thread_position_in_grid]], FractureParams_0 constant* params_72 [[buffer(0)]], atomic<uint> device* atom_72 [[buffer(5)]], uint device* work_72 [[buffer(4)]], uint device* sort_72 [[buffer(11)]], packed_float4 device* loads_72 [[buffer(12)]], packed_float4 device* frames_72 [[buffer(6)]], packed_float4 device* bodies_72 [[buffer(7)]], packed_float4 device* chunks_72 [[buffer(1)]], Record_natural_0 device* manifolds_72 [[buffer(10)]], packed_uint4 device* bonds_72 [[buffer(2)]], uint device* args_72 [[buffer(13)]], uint device* info_72 [[buffer(15)]], ScanParams_0 constant* scan_72 [[buffer(14)]], packed_float4 device* parts_72 [[buffer(3)]], packed_float4 device* colliders_72 [[buffer(8)]], packed_uint4 device* collider_info_72 [[buffer(9)]], packed_float4 device* view_chunks_72 [[buffer(17)]], ViewParams_0 constant* view_72 [[buffer(16)]], packed_float4 device* objects_72 [[buffer(18)]], uint device* shot_bodies_72 [[buffer(20)]], float device* lines_72 [[buffer(19)]], packed_float4 device* geometry_72 [[buffer(21)]], packed_float4 device* shots_72 [[buffer(22)]], packed_float4 device* lp_72 [[buffer(24)]], packed_float4 device* ext_75 [[buffer(23)]], packed_float4 device* engine_contacts_72 [[buffer(25)]], CrushParams_0 constant* crush_72 [[buffer(28)]], packed_float4 device* crush_rw_72 [[buffer(27)]], packed_float4 device* crush_tab_72 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_202;
    (&kernelContext_202)->params_0 = params_72;
    (&kernelContext_202)->atom_0 = atom_72;
    (&kernelContext_202)->work_0 = work_72;
    (&kernelContext_202)->sort_0 = sort_72;
    (&kernelContext_202)->loads_0 = loads_72;
    (&kernelContext_202)->frames_0 = frames_72;
    (&kernelContext_202)->bodies_0 = bodies_72;
    (&kernelContext_202)->chunks_0 = chunks_72;
    (&kernelContext_202)->manifolds_0 = manifolds_72;
    (&kernelContext_202)->bonds_0 = bonds_72;
    (&kernelContext_202)->args_0 = args_72;
    (&kernelContext_202)->info_0 = info_72;
    (&kernelContext_202)->scan_0 = scan_72;
    (&kernelContext_202)->parts_0 = parts_72;
    (&kernelContext_202)->colliders_0 = colliders_72;
    (&kernelContext_202)->collider_info_0 = collider_info_72;
    (&kernelContext_202)->view_chunks_0 = view_chunks_72;
    (&kernelContext_202)->view_0 = view_72;
    (&kernelContext_202)->objects_0 = objects_72;
    (&kernelContext_202)->shot_bodies_0 = shot_bodies_72;
    (&kernelContext_202)->lines_0 = lines_72;
    (&kernelContext_202)->geometry_0 = geometry_72;
    (&kernelContext_202)->shots_0 = shots_72;
    (&kernelContext_202)->lp_0 = lp_72;
    (&kernelContext_202)->ext_0 = ext_75;
    (&kernelContext_202)->engine_contacts_0 = engine_contacts_72;
    (&kernelContext_202)->crush_0 = crush_72;
    (&kernelContext_202)->crush_rw_0 = crush_rw_72;
    (&kernelContext_202)->crush_tab_0 = crush_tab_72;
    threadgroup array<uint, int(1024)> g_scan_72;
    (&kernelContext_202)->g_scan_0 = &g_scan_72;
    threadgroup array<float, int(64)> g_il_best_72;
    (&kernelContext_202)->g_il_best_0 = &g_il_best_72;
    threadgroup array<float, int(256)> g_gi_x_72;
    (&kernelContext_202)->g_gi_x_0 = &g_gi_x_72;
    threadgroup array<float, int(256)> g_gi_m_72;
    (&kernelContext_202)->g_gi_m_0 = &g_gi_m_72;
    threadgroup array<uint, int(1280)> g_gi_lo_72;
    (&kernelContext_202)->g_gi_lo_0 = &g_gi_lo_72;
    threadgroup array<uint, int(1280)> g_gi_hi_72;
    (&kernelContext_202)->g_gi_hi_0 = &g_gi_hi_72;
    cs_pick_0(id_67.x, &kernelContext_202);
    return;
}

[[kernel]] void fr_cs_record(uint3 id_68 [[thread_position_in_grid]], FractureParams_0 constant* params_73 [[buffer(0)]], atomic<uint> device* atom_73 [[buffer(5)]], uint device* work_73 [[buffer(4)]], uint device* sort_73 [[buffer(11)]], packed_float4 device* loads_73 [[buffer(12)]], packed_float4 device* frames_73 [[buffer(6)]], packed_float4 device* bodies_73 [[buffer(7)]], packed_float4 device* chunks_73 [[buffer(1)]], Record_natural_0 device* manifolds_73 [[buffer(10)]], packed_uint4 device* bonds_73 [[buffer(2)]], uint device* args_73 [[buffer(13)]], uint device* info_73 [[buffer(15)]], ScanParams_0 constant* scan_73 [[buffer(14)]], packed_float4 device* parts_73 [[buffer(3)]], packed_float4 device* colliders_73 [[buffer(8)]], packed_uint4 device* collider_info_73 [[buffer(9)]], packed_float4 device* view_chunks_73 [[buffer(17)]], ViewParams_0 constant* view_73 [[buffer(16)]], packed_float4 device* objects_73 [[buffer(18)]], uint device* shot_bodies_73 [[buffer(20)]], float device* lines_73 [[buffer(19)]], packed_float4 device* geometry_73 [[buffer(21)]], packed_float4 device* shots_73 [[buffer(22)]], packed_float4 device* lp_73 [[buffer(24)]], packed_float4 device* ext_76 [[buffer(23)]], packed_float4 device* engine_contacts_73 [[buffer(25)]], CrushParams_0 constant* crush_73 [[buffer(28)]], packed_float4 device* crush_rw_73 [[buffer(27)]], packed_float4 device* crush_tab_73 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_203;
    (&kernelContext_203)->params_0 = params_73;
    (&kernelContext_203)->atom_0 = atom_73;
    (&kernelContext_203)->work_0 = work_73;
    (&kernelContext_203)->sort_0 = sort_73;
    (&kernelContext_203)->loads_0 = loads_73;
    (&kernelContext_203)->frames_0 = frames_73;
    (&kernelContext_203)->bodies_0 = bodies_73;
    (&kernelContext_203)->chunks_0 = chunks_73;
    (&kernelContext_203)->manifolds_0 = manifolds_73;
    (&kernelContext_203)->bonds_0 = bonds_73;
    (&kernelContext_203)->args_0 = args_73;
    (&kernelContext_203)->info_0 = info_73;
    (&kernelContext_203)->scan_0 = scan_73;
    (&kernelContext_203)->parts_0 = parts_73;
    (&kernelContext_203)->colliders_0 = colliders_73;
    (&kernelContext_203)->collider_info_0 = collider_info_73;
    (&kernelContext_203)->view_chunks_0 = view_chunks_73;
    (&kernelContext_203)->view_0 = view_73;
    (&kernelContext_203)->objects_0 = objects_73;
    (&kernelContext_203)->shot_bodies_0 = shot_bodies_73;
    (&kernelContext_203)->lines_0 = lines_73;
    (&kernelContext_203)->geometry_0 = geometry_73;
    (&kernelContext_203)->shots_0 = shots_73;
    (&kernelContext_203)->lp_0 = lp_73;
    (&kernelContext_203)->ext_0 = ext_76;
    (&kernelContext_203)->engine_contacts_0 = engine_contacts_73;
    (&kernelContext_203)->crush_0 = crush_73;
    (&kernelContext_203)->crush_rw_0 = crush_rw_73;
    (&kernelContext_203)->crush_tab_0 = crush_tab_73;
    threadgroup array<uint, int(1024)> g_scan_73;
    (&kernelContext_203)->g_scan_0 = &g_scan_73;
    threadgroup array<float, int(64)> g_il_best_73;
    (&kernelContext_203)->g_il_best_0 = &g_il_best_73;
    threadgroup array<float, int(256)> g_gi_x_73;
    (&kernelContext_203)->g_gi_x_0 = &g_gi_x_73;
    threadgroup array<float, int(256)> g_gi_m_73;
    (&kernelContext_203)->g_gi_m_0 = &g_gi_m_73;
    threadgroup array<uint, int(1280)> g_gi_lo_73;
    (&kernelContext_203)->g_gi_lo_0 = &g_gi_lo_73;
    threadgroup array<uint, int(1280)> g_gi_hi_73;
    (&kernelContext_203)->g_gi_hi_0 = &g_gi_hi_73;
    uint _S1379 = id_68.x;
    uint _S1380 = a_counters_1(&kernelContext_203);
    uint _S1381 = atomic_load_explicit((&kernelContext_203)->atom_0+(_S1380 + 18U), memory_order_relaxed);
    if(_S1379 >= _S1381)
    {
        return;
    }
    uint _S1382 = w_cs_bodies_0(&kernelContext_203);
    uint device* _S1383 = (&kernelContext_203)->work_0+(_S1382 + _S1379);
    uint s_21 = *_S1383;
    uint _S1384 = a_cs_0(*_S1383, &kernelContext_203);
    uint _S1385 = atomic_load_explicit((&kernelContext_203)->atom_0+(_S1384 + 11U), memory_order_relaxed);
    uint key_2 = _S1385 - 1U;
    thread uint k_51;
    thread uint s2_0;
    thread uint ob_6;
    thread uint co_6;
    thread float3 p_21;
    thread float3 u_11;
    thread float v_17;
    thread float m_eff_8;
    thread float t_in_9;
    bool _S1386 = cs_side_0(key_2 / 2U, key_2 % 2U, &k_51, &s2_0, &ob_6, &co_6, &p_21, &u_11, &v_17, &m_eff_8, &t_in_9, &kernelContext_203);
    if(!_S1386)
    {
        return;
    }
    uint4 _S1387 = uint4(*((&kernelContext_203)->collider_info_0+(2U * co_6 + 1U))) ;
    float e_o_0 = (as_type<float>((_S1387.y)));
    float _S1388 = max((as_type<float>((_S1387.z))), 0.00100000004749745f);
    float j_11 = m_eff_8 * v_17;
    float tau_3 = hertz_duration_0(m_eff_8, _S1388, 1.0f / (1.0f / max(e_o_0, 1.0f) + 1.0f / (float4(*((&kernelContext_203)->geometry_0+(3U * k_51 + 1U))) ).w), v_17);
    uint _S1389 = lp_body_0(s_21, &kernelContext_203);
    *((&kernelContext_203)->lp_0+(_S1389 + 2U)) = packed_float4(float4(from_rubble_0(p_21), 3.14159274101257324f * j_11 / (2.0f * tau_3))) ;
    *((&kernelContext_203)->lp_0+(_S1389 + 3U)) = packed_float4(float4(from_rubble_0(u_11), v_17)) ;
    *((&kernelContext_203)->lp_0+(_S1389 + 4U)) = packed_float4(float4(m_eff_8, _S1388, e_o_0, (as_type<float>((ob_6))))) ;
    *((&kernelContext_203)->lp_0+(_S1389 + 5U)) = packed_float4(float4((as_type<float>((k_51))), j_11 / tau_3, 1.0f / (float4(*((&kernelContext_203)->bodies_0+7U * ob_6)) ).w, t_in_9)) ;
    *((&kernelContext_203)->lp_0+(_S1389 + 6U)) = packed_float4(float4((as_type<float>((co_6))), (as_type<float>((_S1387.w))), tau_3, 0.0f)) ;
    atomic_store_explicit((&kernelContext_203)->atom_0+(_S1384 + 1U), k_51 + 1U, memory_order_relaxed);
    uint _S1390 = atomic_fetch_add_explicit((&kernelContext_203)->atom_0+(_S1380 + 16U), 1U, memory_order_relaxed);
    return;
}

[[kernel]] void fr_cs_hertz(uint3 id_69 [[thread_position_in_grid]], FractureParams_0 constant* params_74 [[buffer(0)]], atomic<uint> device* atom_74 [[buffer(5)]], uint device* work_74 [[buffer(4)]], uint device* sort_74 [[buffer(11)]], packed_float4 device* loads_74 [[buffer(12)]], packed_float4 device* frames_74 [[buffer(6)]], packed_float4 device* bodies_74 [[buffer(7)]], packed_float4 device* chunks_74 [[buffer(1)]], Record_natural_0 device* manifolds_74 [[buffer(10)]], packed_uint4 device* bonds_74 [[buffer(2)]], uint device* args_74 [[buffer(13)]], uint device* info_74 [[buffer(15)]], ScanParams_0 constant* scan_74 [[buffer(14)]], packed_float4 device* parts_74 [[buffer(3)]], packed_float4 device* colliders_74 [[buffer(8)]], packed_uint4 device* collider_info_74 [[buffer(9)]], packed_float4 device* view_chunks_74 [[buffer(17)]], ViewParams_0 constant* view_74 [[buffer(16)]], packed_float4 device* objects_74 [[buffer(18)]], uint device* shot_bodies_74 [[buffer(20)]], float device* lines_74 [[buffer(19)]], packed_float4 device* geometry_74 [[buffer(21)]], packed_float4 device* shots_74 [[buffer(22)]], packed_float4 device* lp_74 [[buffer(24)]], packed_float4 device* ext_77 [[buffer(23)]], packed_float4 device* engine_contacts_74 [[buffer(25)]], CrushParams_0 constant* crush_74 [[buffer(28)]], packed_float4 device* crush_rw_74 [[buffer(27)]], packed_float4 device* crush_tab_74 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_204;
    (&kernelContext_204)->params_0 = params_74;
    (&kernelContext_204)->atom_0 = atom_74;
    (&kernelContext_204)->work_0 = work_74;
    (&kernelContext_204)->sort_0 = sort_74;
    (&kernelContext_204)->loads_0 = loads_74;
    (&kernelContext_204)->frames_0 = frames_74;
    (&kernelContext_204)->bodies_0 = bodies_74;
    (&kernelContext_204)->chunks_0 = chunks_74;
    (&kernelContext_204)->manifolds_0 = manifolds_74;
    (&kernelContext_204)->bonds_0 = bonds_74;
    (&kernelContext_204)->args_0 = args_74;
    (&kernelContext_204)->info_0 = info_74;
    (&kernelContext_204)->scan_0 = scan_74;
    (&kernelContext_204)->parts_0 = parts_74;
    (&kernelContext_204)->colliders_0 = colliders_74;
    (&kernelContext_204)->collider_info_0 = collider_info_74;
    (&kernelContext_204)->view_chunks_0 = view_chunks_74;
    (&kernelContext_204)->view_0 = view_74;
    (&kernelContext_204)->objects_0 = objects_74;
    (&kernelContext_204)->shot_bodies_0 = shot_bodies_74;
    (&kernelContext_204)->lines_0 = lines_74;
    (&kernelContext_204)->geometry_0 = geometry_74;
    (&kernelContext_204)->shots_0 = shots_74;
    (&kernelContext_204)->lp_0 = lp_74;
    (&kernelContext_204)->ext_0 = ext_77;
    (&kernelContext_204)->engine_contacts_0 = engine_contacts_74;
    (&kernelContext_204)->crush_0 = crush_74;
    (&kernelContext_204)->crush_rw_0 = crush_rw_74;
    (&kernelContext_204)->crush_tab_0 = crush_tab_74;
    threadgroup array<uint, int(1024)> g_scan_74;
    (&kernelContext_204)->g_scan_0 = &g_scan_74;
    threadgroup array<float, int(64)> g_il_best_74;
    (&kernelContext_204)->g_il_best_0 = &g_il_best_74;
    threadgroup array<float, int(256)> g_gi_x_74;
    (&kernelContext_204)->g_gi_x_0 = &g_gi_x_74;
    threadgroup array<float, int(256)> g_gi_m_74;
    (&kernelContext_204)->g_gi_m_0 = &g_gi_m_74;
    threadgroup array<uint, int(1280)> g_gi_lo_74;
    (&kernelContext_204)->g_gi_lo_0 = &g_gi_lo_74;
    threadgroup array<uint, int(1280)> g_gi_hi_74;
    (&kernelContext_204)->g_gi_hi_0 = &g_gi_hi_74;
    uint i_24 = id_69.x;
    bool _S1391;
    if(i_24 >= (params_74->bond_count_0))
    {
        _S1391 = true;
    }
    else
    {
        uint _S1392 = w_alive_0(&kernelContext_204);
        _S1391 = (*((&kernelContext_204)->work_0+(_S1392 + i_24))) == 0U;
    }
    if(_S1391)
    {
        return;
    }
    uint4 _S1393 = uint4(*((&kernelContext_204)->bonds_0+i_24)) ;
    uint _S1394 = body_of_0(_S1393.x, &kernelContext_204);
    bool _S1395 = cs_struck_1(_S1394, &kernelContext_204);
    if(!_S1395)
    {
        return;
    }
    uint _S1396 = lp_body_0(_S1394, &kernelContext_204);
    bool _S1397 = strike_share_breaks_0(_S1393, (float4(*((&kernelContext_204)->lp_0+(_S1396 + 2U))) ).xyz, (float4(*((&kernelContext_204)->lp_0+(_S1396 + 5U))) ).y, &kernelContext_204);
    if(_S1397)
    {
        uint _S1398 = w_alive_0(&kernelContext_204);
        *((&kernelContext_204)->work_0+(_S1398 + i_24)) = 0U;
        uint _S1399 = a_dirty_0(&kernelContext_204);
        uint _S1400 = atomic_fetch_or_explicit((&kernelContext_204)->atom_0+(_S1399 + _S1394), 1U, memory_order_relaxed);
        uint _S1401 = a_counters_1(&kernelContext_204);
        uint _S1402 = atomic_fetch_add_explicit((&kernelContext_204)->atom_0+_S1401, 1U, memory_order_relaxed);
        uint _S1403 = atomic_fetch_add_explicit((&kernelContext_204)->atom_0+(_S1401 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_24, &kernelContext_204);
        uint _S1404 = atomic_fetch_add_explicit((&kernelContext_204)->atom_0+(_S1401 + 17U), 1U, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_cs_gate2(uint3 id_70 [[thread_position_in_grid]], FractureParams_0 constant* params_75 [[buffer(0)]], atomic<uint> device* atom_75 [[buffer(5)]], uint device* work_75 [[buffer(4)]], uint device* sort_75 [[buffer(11)]], packed_float4 device* loads_75 [[buffer(12)]], packed_float4 device* frames_75 [[buffer(6)]], packed_float4 device* bodies_75 [[buffer(7)]], packed_float4 device* chunks_75 [[buffer(1)]], Record_natural_0 device* manifolds_75 [[buffer(10)]], packed_uint4 device* bonds_75 [[buffer(2)]], uint device* args_75 [[buffer(13)]], uint device* info_75 [[buffer(15)]], ScanParams_0 constant* scan_75 [[buffer(14)]], packed_float4 device* parts_75 [[buffer(3)]], packed_float4 device* colliders_75 [[buffer(8)]], packed_uint4 device* collider_info_75 [[buffer(9)]], packed_float4 device* view_chunks_75 [[buffer(17)]], ViewParams_0 constant* view_75 [[buffer(16)]], packed_float4 device* objects_75 [[buffer(18)]], uint device* shot_bodies_75 [[buffer(20)]], float device* lines_75 [[buffer(19)]], packed_float4 device* geometry_75 [[buffer(21)]], packed_float4 device* shots_75 [[buffer(22)]], packed_float4 device* lp_75 [[buffer(24)]], packed_float4 device* ext_78 [[buffer(23)]], packed_float4 device* engine_contacts_75 [[buffer(25)]], CrushParams_0 constant* crush_75 [[buffer(28)]], packed_float4 device* crush_rw_75 [[buffer(27)]], packed_float4 device* crush_tab_75 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_205;
    (&kernelContext_205)->params_0 = params_75;
    (&kernelContext_205)->atom_0 = atom_75;
    (&kernelContext_205)->work_0 = work_75;
    (&kernelContext_205)->sort_0 = sort_75;
    (&kernelContext_205)->loads_0 = loads_75;
    (&kernelContext_205)->frames_0 = frames_75;
    (&kernelContext_205)->bodies_0 = bodies_75;
    (&kernelContext_205)->chunks_0 = chunks_75;
    (&kernelContext_205)->manifolds_0 = manifolds_75;
    (&kernelContext_205)->bonds_0 = bonds_75;
    (&kernelContext_205)->args_0 = args_75;
    (&kernelContext_205)->info_0 = info_75;
    (&kernelContext_205)->scan_0 = scan_75;
    (&kernelContext_205)->parts_0 = parts_75;
    (&kernelContext_205)->colliders_0 = colliders_75;
    (&kernelContext_205)->collider_info_0 = collider_info_75;
    (&kernelContext_205)->view_chunks_0 = view_chunks_75;
    (&kernelContext_205)->view_0 = view_75;
    (&kernelContext_205)->objects_0 = objects_75;
    (&kernelContext_205)->shot_bodies_0 = shot_bodies_75;
    (&kernelContext_205)->lines_0 = lines_75;
    (&kernelContext_205)->geometry_0 = geometry_75;
    (&kernelContext_205)->shots_0 = shots_75;
    (&kernelContext_205)->lp_0 = lp_75;
    (&kernelContext_205)->ext_0 = ext_78;
    (&kernelContext_205)->engine_contacts_0 = engine_contacts_75;
    (&kernelContext_205)->crush_0 = crush_75;
    (&kernelContext_205)->crush_rw_0 = crush_rw_75;
    (&kernelContext_205)->crush_tab_0 = crush_tab_75;
    threadgroup array<uint, int(1024)> g_scan_75;
    (&kernelContext_205)->g_scan_0 = &g_scan_75;
    threadgroup array<float, int(64)> g_il_best_75;
    (&kernelContext_205)->g_il_best_0 = &g_il_best_75;
    threadgroup array<float, int(256)> g_gi_x_75;
    (&kernelContext_205)->g_gi_x_0 = &g_gi_x_75;
    threadgroup array<float, int(256)> g_gi_m_75;
    (&kernelContext_205)->g_gi_m_0 = &g_gi_m_75;
    threadgroup array<uint, int(1280)> g_gi_lo_75;
    (&kernelContext_205)->g_gi_lo_0 = &g_gi_lo_75;
    threadgroup array<uint, int(1280)> g_gi_hi_75;
    (&kernelContext_205)->g_gi_hi_0 = &g_gi_hi_75;
    uint _S1405 = a_counters_1(&kernelContext_205);
    uint _S1406 = atomic_load_explicit((&kernelContext_205)->atom_0+_S1405, memory_order_relaxed);
    uint _S1407;
    if(_S1406 > 0U)
    {
        uint _S1408 = cs_rows_0(&kernelContext_205);
        uint _S1409 = groups_of_0(_S1408, 64U);
        _S1407 = _S1409;
    }
    else
    {
        _S1407 = 0U;
    }
    set_args_0(13U, _S1407, &kernelContext_205);
    return;
}

uint lp_anchor_0(uint r_27, uint side_7, KernelContext_0 thread* kernelContext_206)
{
    return 22U * kernelContext_206->params_0->chunk_count_0 + 7U * kernelContext_206->params_0->body_count_0 + kernelContext_206->params_0->chunk_count_0 + 2U * r_27 + side_7;
}

[[kernel]] void fr_cs_save(uint3 id_71 [[thread_position_in_grid]], FractureParams_0 constant* params_76 [[buffer(0)]], atomic<uint> device* atom_76 [[buffer(5)]], uint device* work_76 [[buffer(4)]], uint device* sort_76 [[buffer(11)]], packed_float4 device* loads_76 [[buffer(12)]], packed_float4 device* frames_76 [[buffer(6)]], packed_float4 device* bodies_76 [[buffer(7)]], packed_float4 device* chunks_76 [[buffer(1)]], Record_natural_0 device* manifolds_76 [[buffer(10)]], packed_uint4 device* bonds_76 [[buffer(2)]], uint device* args_76 [[buffer(13)]], uint device* info_76 [[buffer(15)]], ScanParams_0 constant* scan_76 [[buffer(14)]], packed_float4 device* parts_76 [[buffer(3)]], packed_float4 device* colliders_76 [[buffer(8)]], packed_uint4 device* collider_info_76 [[buffer(9)]], packed_float4 device* view_chunks_76 [[buffer(17)]], ViewParams_0 constant* view_76 [[buffer(16)]], packed_float4 device* objects_76 [[buffer(18)]], uint device* shot_bodies_76 [[buffer(20)]], float device* lines_76 [[buffer(19)]], packed_float4 device* geometry_76 [[buffer(21)]], packed_float4 device* shots_76 [[buffer(22)]], packed_float4 device* lp_76 [[buffer(24)]], packed_float4 device* ext_79 [[buffer(23)]], packed_float4 device* engine_contacts_76 [[buffer(25)]], CrushParams_0 constant* crush_76 [[buffer(28)]], packed_float4 device* crush_rw_76 [[buffer(27)]], packed_float4 device* crush_tab_76 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_207;
    (&kernelContext_207)->params_0 = params_76;
    (&kernelContext_207)->atom_0 = atom_76;
    (&kernelContext_207)->work_0 = work_76;
    (&kernelContext_207)->sort_0 = sort_76;
    (&kernelContext_207)->loads_0 = loads_76;
    (&kernelContext_207)->frames_0 = frames_76;
    (&kernelContext_207)->bodies_0 = bodies_76;
    (&kernelContext_207)->chunks_0 = chunks_76;
    (&kernelContext_207)->manifolds_0 = manifolds_76;
    (&kernelContext_207)->bonds_0 = bonds_76;
    (&kernelContext_207)->args_0 = args_76;
    (&kernelContext_207)->info_0 = info_76;
    (&kernelContext_207)->scan_0 = scan_76;
    (&kernelContext_207)->parts_0 = parts_76;
    (&kernelContext_207)->colliders_0 = colliders_76;
    (&kernelContext_207)->collider_info_0 = collider_info_76;
    (&kernelContext_207)->view_chunks_0 = view_chunks_76;
    (&kernelContext_207)->view_0 = view_76;
    (&kernelContext_207)->objects_0 = objects_76;
    (&kernelContext_207)->shot_bodies_0 = shot_bodies_76;
    (&kernelContext_207)->lines_0 = lines_76;
    (&kernelContext_207)->geometry_0 = geometry_76;
    (&kernelContext_207)->shots_0 = shots_76;
    (&kernelContext_207)->lp_0 = lp_76;
    (&kernelContext_207)->ext_0 = ext_79;
    (&kernelContext_207)->engine_contacts_0 = engine_contacts_76;
    (&kernelContext_207)->crush_0 = crush_76;
    (&kernelContext_207)->crush_rw_0 = crush_rw_76;
    (&kernelContext_207)->crush_tab_0 = crush_tab_76;
    threadgroup array<uint, int(1024)> g_scan_76;
    (&kernelContext_207)->g_scan_0 = &g_scan_76;
    threadgroup array<float, int(64)> g_il_best_76;
    (&kernelContext_207)->g_il_best_0 = &g_il_best_76;
    threadgroup array<float, int(256)> g_gi_x_76;
    (&kernelContext_207)->g_gi_x_0 = &g_gi_x_76;
    threadgroup array<float, int(256)> g_gi_m_76;
    (&kernelContext_207)->g_gi_m_0 = &g_gi_m_76;
    threadgroup array<uint, int(1280)> g_gi_lo_76;
    (&kernelContext_207)->g_gi_lo_0 = &g_gi_lo_76;
    threadgroup array<uint, int(1280)> g_gi_hi_76;
    (&kernelContext_207)->g_gi_hi_0 = &g_gi_hi_76;
    uint r_28 = id_71.x;
    uint _S1410 = cs_rows_0(&kernelContext_207);
    if(r_28 >= _S1410)
    {
        return;
    }
    uint _S1411 = cs_row_0(r_28, &kernelContext_207);
    uint4 _S1412 = (as_type<uint4>((float4(*((&kernelContext_207)->engine_contacts_0+_S1411)) )));
    uint side_8 = 0U;
    for(;;)
    {
        if(side_8 < 2U)
        {
        }
        else
        {
            break;
        }
        float4 _S1413 = float4(0.0f) ;
        bool _S1414 = side_8 == 0U;
        uint col_1;
        if(_S1414)
        {
            col_1 = _S1412.x;
        }
        else
        {
            col_1 = _S1412.y;
        }
        uint k_52;
        if((_S1412.w) != 0U)
        {
            k_52 = (uint4(*((&kernelContext_207)->collider_info_0+2U * col_1)) ).x;
        }
        else
        {
            k_52 = 4294967295U;
        }
        bool _S1415;
        if(k_52 != 4294967295U)
        {
            _S1415 = k_52 < ((&kernelContext_207)->params_0->chunk_count_0);
        }
        else
        {
            _S1415 = false;
        }
        bool _S1416;
        if(_S1415)
        {
            uint _S1417 = body_of_0(k_52, &kernelContext_207);
            bool _S1418 = dirty_0(_S1417, &kernelContext_207);
            _S1416 = _S1418;
        }
        else
        {
            _S1416 = false;
        }
        float4 saved_0;
        if(_S1416)
        {
            uint _S1419 = body_of_0(k_52, &kernelContext_207);
            uint at_21 = 7U * _S1419;
            float3 anchor_0;
            if(_S1414)
            {
                anchor_0 = (float4(*((&kernelContext_207)->engine_contacts_0+(_S1411 + 2U))) ).xyz;
            }
            else
            {
                anchor_0 = (float4(*((&kernelContext_207)->engine_contacts_0+(_S1411 + 3U))) ).xyz;
            }
            float3 _S1420 = (float4(*((&kernelContext_207)->bodies_0+at_21)) ).xyz;
            thread Quat_0 _S1421 = quat_of_0(float4(*((&kernelContext_207)->bodies_0+(at_21 + 1U))) );
            float3 _S1422 = rotate_0(&_S1421, anchor_0);
            saved_0 = float4(_S1420 + _S1422, 1.0f);
        }
        else
        {
            saved_0 = _S1413;
        }
        uint _S1423 = lp_anchor_0(r_28, side_8, &kernelContext_207);
        *((&kernelContext_207)->lp_0+_S1423) = packed_float4(saved_0) ;
        side_8 = side_8 + 1U;
    }
    return;
}

[[kernel]] void fr_cs_clean(uint3 id_72 [[thread_position_in_grid]], FractureParams_0 constant* params_77 [[buffer(0)]], atomic<uint> device* atom_77 [[buffer(5)]], uint device* work_77 [[buffer(4)]], uint device* sort_77 [[buffer(11)]], packed_float4 device* loads_77 [[buffer(12)]], packed_float4 device* frames_77 [[buffer(6)]], packed_float4 device* bodies_77 [[buffer(7)]], packed_float4 device* chunks_77 [[buffer(1)]], Record_natural_0 device* manifolds_77 [[buffer(10)]], packed_uint4 device* bonds_77 [[buffer(2)]], uint device* args_77 [[buffer(13)]], uint device* info_77 [[buffer(15)]], ScanParams_0 constant* scan_77 [[buffer(14)]], packed_float4 device* parts_77 [[buffer(3)]], packed_float4 device* colliders_77 [[buffer(8)]], packed_uint4 device* collider_info_77 [[buffer(9)]], packed_float4 device* view_chunks_77 [[buffer(17)]], ViewParams_0 constant* view_77 [[buffer(16)]], packed_float4 device* objects_77 [[buffer(18)]], uint device* shot_bodies_77 [[buffer(20)]], float device* lines_77 [[buffer(19)]], packed_float4 device* geometry_77 [[buffer(21)]], packed_float4 device* shots_77 [[buffer(22)]], packed_float4 device* lp_77 [[buffer(24)]], packed_float4 device* ext_80 [[buffer(23)]], packed_float4 device* engine_contacts_77 [[buffer(25)]], CrushParams_0 constant* crush_77 [[buffer(28)]], packed_float4 device* crush_rw_77 [[buffer(27)]], packed_float4 device* crush_tab_77 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_208;
    (&kernelContext_208)->params_0 = params_77;
    (&kernelContext_208)->atom_0 = atom_77;
    (&kernelContext_208)->work_0 = work_77;
    (&kernelContext_208)->sort_0 = sort_77;
    (&kernelContext_208)->loads_0 = loads_77;
    (&kernelContext_208)->frames_0 = frames_77;
    (&kernelContext_208)->bodies_0 = bodies_77;
    (&kernelContext_208)->chunks_0 = chunks_77;
    (&kernelContext_208)->manifolds_0 = manifolds_77;
    (&kernelContext_208)->bonds_0 = bonds_77;
    (&kernelContext_208)->args_0 = args_77;
    (&kernelContext_208)->info_0 = info_77;
    (&kernelContext_208)->scan_0 = scan_77;
    (&kernelContext_208)->parts_0 = parts_77;
    (&kernelContext_208)->colliders_0 = colliders_77;
    (&kernelContext_208)->collider_info_0 = collider_info_77;
    (&kernelContext_208)->view_chunks_0 = view_chunks_77;
    (&kernelContext_208)->view_0 = view_77;
    (&kernelContext_208)->objects_0 = objects_77;
    (&kernelContext_208)->shot_bodies_0 = shot_bodies_77;
    (&kernelContext_208)->lines_0 = lines_77;
    (&kernelContext_208)->geometry_0 = geometry_77;
    (&kernelContext_208)->shots_0 = shots_77;
    (&kernelContext_208)->lp_0 = lp_77;
    (&kernelContext_208)->ext_0 = ext_80;
    (&kernelContext_208)->engine_contacts_0 = engine_contacts_77;
    (&kernelContext_208)->crush_0 = crush_77;
    (&kernelContext_208)->crush_rw_0 = crush_rw_77;
    (&kernelContext_208)->crush_tab_0 = crush_tab_77;
    threadgroup array<uint, int(1024)> g_scan_77;
    (&kernelContext_208)->g_scan_0 = &g_scan_77;
    threadgroup array<float, int(64)> g_il_best_77;
    (&kernelContext_208)->g_il_best_0 = &g_il_best_77;
    threadgroup array<float, int(256)> g_gi_x_77;
    (&kernelContext_208)->g_gi_x_0 = &g_gi_x_77;
    threadgroup array<float, int(256)> g_gi_m_77;
    (&kernelContext_208)->g_gi_m_0 = &g_gi_m_77;
    threadgroup array<uint, int(1280)> g_gi_lo_77;
    (&kernelContext_208)->g_gi_lo_0 = &g_gi_lo_77;
    threadgroup array<uint, int(1280)> g_gi_hi_77;
    (&kernelContext_208)->g_gi_hi_0 = &g_gi_hi_77;
    uint _S1424 = id_72.x;
    uint _S1425 = a_counters_1(&kernelContext_208);
    uint _S1426 = atomic_load_explicit((&kernelContext_208)->atom_0+(_S1425 + 18U), memory_order_relaxed);
    if(_S1424 >= _S1426)
    {
        return;
    }
    uint _S1427 = w_cs_bodies_0(&kernelContext_208);
    uint _S1428 = a_cs_0(*((&kernelContext_208)->work_0+(_S1427 + _S1424)), &kernelContext_208);
    uint w_8 = 0U;
    for(;;)
    {
        if(w_8 < 12U)
        {
        }
        else
        {
            break;
        }
        atomic_store_explicit((&kernelContext_208)->atom_0+(_S1428 + w_8), 0U, memory_order_relaxed);
        w_8 = w_8 + 1U;
    }
    return;
}

[[kernel]] void fr_cs_fix(uint3 id_73 [[thread_position_in_grid]], FractureParams_0 constant* params_78 [[buffer(0)]], atomic<uint> device* atom_78 [[buffer(5)]], uint device* work_78 [[buffer(4)]], uint device* sort_78 [[buffer(11)]], packed_float4 device* loads_78 [[buffer(12)]], packed_float4 device* frames_78 [[buffer(6)]], packed_float4 device* bodies_78 [[buffer(7)]], packed_float4 device* chunks_78 [[buffer(1)]], Record_natural_0 device* manifolds_78 [[buffer(10)]], packed_uint4 device* bonds_78 [[buffer(2)]], uint device* args_78 [[buffer(13)]], uint device* info_78 [[buffer(15)]], ScanParams_0 constant* scan_78 [[buffer(14)]], packed_float4 device* parts_78 [[buffer(3)]], packed_float4 device* colliders_78 [[buffer(8)]], packed_uint4 device* collider_info_78 [[buffer(9)]], packed_float4 device* view_chunks_78 [[buffer(17)]], ViewParams_0 constant* view_78 [[buffer(16)]], packed_float4 device* objects_78 [[buffer(18)]], uint device* shot_bodies_78 [[buffer(20)]], float device* lines_78 [[buffer(19)]], packed_float4 device* geometry_78 [[buffer(21)]], packed_float4 device* shots_78 [[buffer(22)]], packed_float4 device* lp_78 [[buffer(24)]], packed_float4 device* ext_81 [[buffer(23)]], packed_float4 device* engine_contacts_78 [[buffer(25)]], CrushParams_0 constant* crush_78 [[buffer(28)]], packed_float4 device* crush_rw_78 [[buffer(27)]], packed_float4 device* crush_tab_78 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_209;
    (&kernelContext_209)->params_0 = params_78;
    (&kernelContext_209)->atom_0 = atom_78;
    (&kernelContext_209)->work_0 = work_78;
    (&kernelContext_209)->sort_0 = sort_78;
    (&kernelContext_209)->loads_0 = loads_78;
    (&kernelContext_209)->frames_0 = frames_78;
    (&kernelContext_209)->bodies_0 = bodies_78;
    (&kernelContext_209)->chunks_0 = chunks_78;
    (&kernelContext_209)->manifolds_0 = manifolds_78;
    (&kernelContext_209)->bonds_0 = bonds_78;
    (&kernelContext_209)->args_0 = args_78;
    (&kernelContext_209)->info_0 = info_78;
    (&kernelContext_209)->scan_0 = scan_78;
    (&kernelContext_209)->parts_0 = parts_78;
    (&kernelContext_209)->colliders_0 = colliders_78;
    (&kernelContext_209)->collider_info_0 = collider_info_78;
    (&kernelContext_209)->view_chunks_0 = view_chunks_78;
    (&kernelContext_209)->view_0 = view_78;
    (&kernelContext_209)->objects_0 = objects_78;
    (&kernelContext_209)->shot_bodies_0 = shot_bodies_78;
    (&kernelContext_209)->lines_0 = lines_78;
    (&kernelContext_209)->geometry_0 = geometry_78;
    (&kernelContext_209)->shots_0 = shots_78;
    (&kernelContext_209)->lp_0 = lp_78;
    (&kernelContext_209)->ext_0 = ext_81;
    (&kernelContext_209)->engine_contacts_0 = engine_contacts_78;
    (&kernelContext_209)->crush_0 = crush_78;
    (&kernelContext_209)->crush_rw_0 = crush_rw_78;
    (&kernelContext_209)->crush_tab_0 = crush_tab_78;
    threadgroup array<uint, int(1024)> g_scan_78;
    (&kernelContext_209)->g_scan_0 = &g_scan_78;
    threadgroup array<float, int(64)> g_il_best_78;
    (&kernelContext_209)->g_il_best_0 = &g_il_best_78;
    threadgroup array<float, int(256)> g_gi_x_78;
    (&kernelContext_209)->g_gi_x_0 = &g_gi_x_78;
    threadgroup array<float, int(256)> g_gi_m_78;
    (&kernelContext_209)->g_gi_m_0 = &g_gi_m_78;
    threadgroup array<uint, int(1280)> g_gi_lo_78;
    (&kernelContext_209)->g_gi_lo_0 = &g_gi_lo_78;
    threadgroup array<uint, int(1280)> g_gi_hi_78;
    (&kernelContext_209)->g_gi_hi_0 = &g_gi_hi_78;
    uint r_29 = id_73.x;
    uint _S1429 = cs_rows_0(&kernelContext_209);
    if(r_29 >= _S1429)
    {
        return;
    }
    uint _S1430 = cs_row_0(r_29, &kernelContext_209);
    uint4 _S1431 = (as_type<uint4>((float4(*((&kernelContext_209)->engine_contacts_0+_S1430)) )));
    bool moved_0 = false;
    uint side_9 = 0U;
    for(;;)
    {
        if(side_9 < 2U)
        {
        }
        else
        {
            break;
        }
        uint _S1432 = lp_anchor_0(r_29, side_9, &kernelContext_209);
        float4 _S1433 = float4(*((&kernelContext_209)->lp_0+_S1432)) ;
        if((_S1433.w) == 0.0f)
        {
            side_9 = side_9 + 1U;
            continue;
        }
        uint col_2;
        if(side_9 == 0U)
        {
            col_2 = _S1431.x;
        }
        else
        {
            col_2 = _S1431.y;
        }
        uint at_22 = 7U * (as_type<uint>(((float4(*((&kernelContext_209)->colliders_0+4U * col_2)) ).x)));
        thread Quat_0 _S1434 = quat_of_0(float4(*((&kernelContext_209)->bodies_0+(at_22 + 1U))) );
        Quat_0 _S1435 = conj_0(&_S1434);
        float3 _S1436 = _S1433.xyz - (float4(*((&kernelContext_209)->bodies_0+at_22)) ).xyz;
        thread Quat_0 _S1437 = _S1435;
        float3 _S1438 = rotate_0(&_S1437, _S1436);
        (*((&kernelContext_209)->engine_contacts_0+(_S1430 + 2U + side_9))).xyz = _S1438;
        moved_0 = true;
        side_9 = side_9 + 1U;
    }
    if(moved_0)
    {
        (*((&kernelContext_209)->engine_contacts_0+(_S1430 + 4U)))[int(3)] = 0.0f;
        (*((&kernelContext_209)->engine_contacts_0+(_S1430 + 5U)))[int(3)] = 0.0f;
        uint _S1439 = _S1430 + 6U;
        *((&kernelContext_209)->engine_contacts_0+_S1439) = packed_float4(float4(1.0f, 1.0f, 0.0f, (float4(*((&kernelContext_209)->engine_contacts_0+_S1439)) ).w)) ;
        (*((&kernelContext_209)->engine_contacts_0+(_S1430 + 7U)))[int(1)] = 0.0f;
    }
    return;
}

[[kernel]] void fr_cs_count(uint3 id_74 [[thread_position_in_grid]], FractureParams_0 constant* params_79 [[buffer(0)]], atomic<uint> device* atom_79 [[buffer(5)]], uint device* work_79 [[buffer(4)]], uint device* sort_79 [[buffer(11)]], packed_float4 device* loads_79 [[buffer(12)]], packed_float4 device* frames_79 [[buffer(6)]], packed_float4 device* bodies_79 [[buffer(7)]], packed_float4 device* chunks_79 [[buffer(1)]], Record_natural_0 device* manifolds_79 [[buffer(10)]], packed_uint4 device* bonds_79 [[buffer(2)]], uint device* args_79 [[buffer(13)]], uint device* info_79 [[buffer(15)]], ScanParams_0 constant* scan_79 [[buffer(14)]], packed_float4 device* parts_79 [[buffer(3)]], packed_float4 device* colliders_79 [[buffer(8)]], packed_uint4 device* collider_info_79 [[buffer(9)]], packed_float4 device* view_chunks_79 [[buffer(17)]], ViewParams_0 constant* view_79 [[buffer(16)]], packed_float4 device* objects_79 [[buffer(18)]], uint device* shot_bodies_79 [[buffer(20)]], float device* lines_79 [[buffer(19)]], packed_float4 device* geometry_79 [[buffer(21)]], packed_float4 device* shots_79 [[buffer(22)]], packed_float4 device* lp_79 [[buffer(24)]], packed_float4 device* ext_82 [[buffer(23)]], packed_float4 device* engine_contacts_79 [[buffer(25)]], CrushParams_0 constant* crush_79 [[buffer(28)]], packed_float4 device* crush_rw_79 [[buffer(27)]], packed_float4 device* crush_tab_79 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_210;
    (&kernelContext_210)->params_0 = params_79;
    (&kernelContext_210)->atom_0 = atom_79;
    (&kernelContext_210)->work_0 = work_79;
    (&kernelContext_210)->sort_0 = sort_79;
    (&kernelContext_210)->loads_0 = loads_79;
    (&kernelContext_210)->frames_0 = frames_79;
    (&kernelContext_210)->bodies_0 = bodies_79;
    (&kernelContext_210)->chunks_0 = chunks_79;
    (&kernelContext_210)->manifolds_0 = manifolds_79;
    (&kernelContext_210)->bonds_0 = bonds_79;
    (&kernelContext_210)->args_0 = args_79;
    (&kernelContext_210)->info_0 = info_79;
    (&kernelContext_210)->scan_0 = scan_79;
    (&kernelContext_210)->parts_0 = parts_79;
    (&kernelContext_210)->colliders_0 = colliders_79;
    (&kernelContext_210)->collider_info_0 = collider_info_79;
    (&kernelContext_210)->view_chunks_0 = view_chunks_79;
    (&kernelContext_210)->view_0 = view_79;
    (&kernelContext_210)->objects_0 = objects_79;
    (&kernelContext_210)->shot_bodies_0 = shot_bodies_79;
    (&kernelContext_210)->lines_0 = lines_79;
    (&kernelContext_210)->geometry_0 = geometry_79;
    (&kernelContext_210)->shots_0 = shots_79;
    (&kernelContext_210)->lp_0 = lp_79;
    (&kernelContext_210)->ext_0 = ext_82;
    (&kernelContext_210)->engine_contacts_0 = engine_contacts_79;
    (&kernelContext_210)->crush_0 = crush_79;
    (&kernelContext_210)->crush_rw_0 = crush_rw_79;
    (&kernelContext_210)->crush_tab_0 = crush_tab_79;
    threadgroup array<uint, int(1024)> g_scan_79;
    (&kernelContext_210)->g_scan_0 = &g_scan_79;
    threadgroup array<float, int(64)> g_il_best_79;
    (&kernelContext_210)->g_il_best_0 = &g_il_best_79;
    threadgroup array<float, int(256)> g_gi_x_79;
    (&kernelContext_210)->g_gi_x_0 = &g_gi_x_79;
    threadgroup array<float, int(256)> g_gi_m_79;
    (&kernelContext_210)->g_gi_m_0 = &g_gi_m_79;
    threadgroup array<uint, int(1280)> g_gi_lo_79;
    (&kernelContext_210)->g_gi_lo_0 = &g_gi_lo_79;
    threadgroup array<uint, int(1280)> g_gi_hi_79;
    (&kernelContext_210)->g_gi_hi_0 = &g_gi_hi_79;
    uint k_53 = id_74.x;
    if(k_53 >= (params_79->chunk_count_0))
    {
        return;
    }
    uint _S1440 = body_of_0(k_53, &kernelContext_210);
    bool _S1441 = cs_struck_1(_S1440, &kernelContext_210);
    if(!_S1441)
    {
        return;
    }
    uint _S1442 = a_cs_0(_S1440, &kernelContext_210);
    uint _S1443 = atomic_fetch_max_explicit((&kernelContext_210)->atom_0+(_S1442 + 3U), ~k_53, memory_order_relaxed);
    if(((&kernelContext_210)->info_0[k_53] & 1U) != 0U)
    {
        atomic_store_explicit((&kernelContext_210)->atom_0+(_S1442 + 4U), 1U, memory_order_relaxed);
    }
    uint _S1444 = atomic_fetch_add_explicit((&kernelContext_210)->atom_0+(_S1442 + 5U), 1U, memory_order_relaxed);
    return;
}

[[kernel]] void fr_cs_base(uint3 id_75 [[thread_position_in_grid]], FractureParams_0 constant* params_80 [[buffer(0)]], atomic<uint> device* atom_80 [[buffer(5)]], uint device* work_80 [[buffer(4)]], uint device* sort_80 [[buffer(11)]], packed_float4 device* loads_80 [[buffer(12)]], packed_float4 device* frames_80 [[buffer(6)]], packed_float4 device* bodies_80 [[buffer(7)]], packed_float4 device* chunks_80 [[buffer(1)]], Record_natural_0 device* manifolds_80 [[buffer(10)]], packed_uint4 device* bonds_80 [[buffer(2)]], uint device* args_80 [[buffer(13)]], uint device* info_80 [[buffer(15)]], ScanParams_0 constant* scan_80 [[buffer(14)]], packed_float4 device* parts_80 [[buffer(3)]], packed_float4 device* colliders_80 [[buffer(8)]], packed_uint4 device* collider_info_80 [[buffer(9)]], packed_float4 device* view_chunks_80 [[buffer(17)]], ViewParams_0 constant* view_80 [[buffer(16)]], packed_float4 device* objects_80 [[buffer(18)]], uint device* shot_bodies_80 [[buffer(20)]], float device* lines_80 [[buffer(19)]], packed_float4 device* geometry_80 [[buffer(21)]], packed_float4 device* shots_80 [[buffer(22)]], packed_float4 device* lp_80 [[buffer(24)]], packed_float4 device* ext_83 [[buffer(23)]], packed_float4 device* engine_contacts_80 [[buffer(25)]], CrushParams_0 constant* crush_80 [[buffer(28)]], packed_float4 device* crush_rw_80 [[buffer(27)]], packed_float4 device* crush_tab_80 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_211;
    (&kernelContext_211)->params_0 = params_80;
    (&kernelContext_211)->atom_0 = atom_80;
    (&kernelContext_211)->work_0 = work_80;
    (&kernelContext_211)->sort_0 = sort_80;
    (&kernelContext_211)->loads_0 = loads_80;
    (&kernelContext_211)->frames_0 = frames_80;
    (&kernelContext_211)->bodies_0 = bodies_80;
    (&kernelContext_211)->chunks_0 = chunks_80;
    (&kernelContext_211)->manifolds_0 = manifolds_80;
    (&kernelContext_211)->bonds_0 = bonds_80;
    (&kernelContext_211)->args_0 = args_80;
    (&kernelContext_211)->info_0 = info_80;
    (&kernelContext_211)->scan_0 = scan_80;
    (&kernelContext_211)->parts_0 = parts_80;
    (&kernelContext_211)->colliders_0 = colliders_80;
    (&kernelContext_211)->collider_info_0 = collider_info_80;
    (&kernelContext_211)->view_chunks_0 = view_chunks_80;
    (&kernelContext_211)->view_0 = view_80;
    (&kernelContext_211)->objects_0 = objects_80;
    (&kernelContext_211)->shot_bodies_0 = shot_bodies_80;
    (&kernelContext_211)->lines_0 = lines_80;
    (&kernelContext_211)->geometry_0 = geometry_80;
    (&kernelContext_211)->shots_0 = shots_80;
    (&kernelContext_211)->lp_0 = lp_80;
    (&kernelContext_211)->ext_0 = ext_83;
    (&kernelContext_211)->engine_contacts_0 = engine_contacts_80;
    (&kernelContext_211)->crush_0 = crush_80;
    (&kernelContext_211)->crush_rw_0 = crush_rw_80;
    (&kernelContext_211)->crush_tab_0 = crush_tab_80;
    threadgroup array<uint, int(1024)> g_scan_80;
    (&kernelContext_211)->g_scan_0 = &g_scan_80;
    threadgroup array<float, int(64)> g_il_best_80;
    (&kernelContext_211)->g_il_best_0 = &g_il_best_80;
    threadgroup array<float, int(256)> g_gi_x_80;
    (&kernelContext_211)->g_gi_x_0 = &g_gi_x_80;
    threadgroup array<float, int(256)> g_gi_m_80;
    (&kernelContext_211)->g_gi_m_0 = &g_gi_m_80;
    threadgroup array<uint, int(1280)> g_gi_lo_80;
    (&kernelContext_211)->g_gi_lo_0 = &g_gi_lo_80;
    threadgroup array<uint, int(1280)> g_gi_hi_80;
    (&kernelContext_211)->g_gi_hi_0 = &g_gi_hi_80;
    uint _S1445 = id_75.x;
    uint _S1446 = a_counters_1(&kernelContext_211);
    uint _S1447 = atomic_load_explicit((&kernelContext_211)->atom_0+(_S1446 + 18U), memory_order_relaxed);
    if(_S1445 >= _S1447)
    {
        return;
    }
    uint _S1448 = w_cs_bodies_0(&kernelContext_211);
    uint _S1449 = a_cs_0(*((&kernelContext_211)->work_0+(_S1448 + _S1445)), &kernelContext_211);
    atomic<uint> device* _S1450 = (&kernelContext_211)->atom_0+(_S1449 + 6U);
    atomic<uint> device* _S1451 = (&kernelContext_211)->atom_0+(_S1446 + 19U);
    uint _S1452 = atomic_load_explicit((&kernelContext_211)->atom_0+(_S1449 + 5U), memory_order_relaxed);
    uint _S1453 = atomic_fetch_add_explicit(_S1451, _S1452, memory_order_relaxed);
    atomic_store_explicit(_S1450, _S1453, memory_order_relaxed);
    return;
}

[[kernel]] void fr_cs_collect(uint3 id_76 [[thread_position_in_grid]], FractureParams_0 constant* params_81 [[buffer(0)]], atomic<uint> device* atom_81 [[buffer(5)]], uint device* work_81 [[buffer(4)]], uint device* sort_81 [[buffer(11)]], packed_float4 device* loads_81 [[buffer(12)]], packed_float4 device* frames_81 [[buffer(6)]], packed_float4 device* bodies_81 [[buffer(7)]], packed_float4 device* chunks_81 [[buffer(1)]], Record_natural_0 device* manifolds_81 [[buffer(10)]], packed_uint4 device* bonds_81 [[buffer(2)]], uint device* args_81 [[buffer(13)]], uint device* info_81 [[buffer(15)]], ScanParams_0 constant* scan_81 [[buffer(14)]], packed_float4 device* parts_81 [[buffer(3)]], packed_float4 device* colliders_81 [[buffer(8)]], packed_uint4 device* collider_info_81 [[buffer(9)]], packed_float4 device* view_chunks_81 [[buffer(17)]], ViewParams_0 constant* view_81 [[buffer(16)]], packed_float4 device* objects_81 [[buffer(18)]], uint device* shot_bodies_81 [[buffer(20)]], float device* lines_81 [[buffer(19)]], packed_float4 device* geometry_81 [[buffer(21)]], packed_float4 device* shots_81 [[buffer(22)]], packed_float4 device* lp_81 [[buffer(24)]], packed_float4 device* ext_84 [[buffer(23)]], packed_float4 device* engine_contacts_81 [[buffer(25)]], CrushParams_0 constant* crush_81 [[buffer(28)]], packed_float4 device* crush_rw_81 [[buffer(27)]], packed_float4 device* crush_tab_81 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_212;
    (&kernelContext_212)->params_0 = params_81;
    (&kernelContext_212)->atom_0 = atom_81;
    (&kernelContext_212)->work_0 = work_81;
    (&kernelContext_212)->sort_0 = sort_81;
    (&kernelContext_212)->loads_0 = loads_81;
    (&kernelContext_212)->frames_0 = frames_81;
    (&kernelContext_212)->bodies_0 = bodies_81;
    (&kernelContext_212)->chunks_0 = chunks_81;
    (&kernelContext_212)->manifolds_0 = manifolds_81;
    (&kernelContext_212)->bonds_0 = bonds_81;
    (&kernelContext_212)->args_0 = args_81;
    (&kernelContext_212)->info_0 = info_81;
    (&kernelContext_212)->scan_0 = scan_81;
    (&kernelContext_212)->parts_0 = parts_81;
    (&kernelContext_212)->colliders_0 = colliders_81;
    (&kernelContext_212)->collider_info_0 = collider_info_81;
    (&kernelContext_212)->view_chunks_0 = view_chunks_81;
    (&kernelContext_212)->view_0 = view_81;
    (&kernelContext_212)->objects_0 = objects_81;
    (&kernelContext_212)->shot_bodies_0 = shot_bodies_81;
    (&kernelContext_212)->lines_0 = lines_81;
    (&kernelContext_212)->geometry_0 = geometry_81;
    (&kernelContext_212)->shots_0 = shots_81;
    (&kernelContext_212)->lp_0 = lp_81;
    (&kernelContext_212)->ext_0 = ext_84;
    (&kernelContext_212)->engine_contacts_0 = engine_contacts_81;
    (&kernelContext_212)->crush_0 = crush_81;
    (&kernelContext_212)->crush_rw_0 = crush_rw_81;
    (&kernelContext_212)->crush_tab_0 = crush_tab_81;
    threadgroup array<uint, int(1024)> g_scan_81;
    (&kernelContext_212)->g_scan_0 = &g_scan_81;
    threadgroup array<float, int(64)> g_il_best_81;
    (&kernelContext_212)->g_il_best_0 = &g_il_best_81;
    threadgroup array<float, int(256)> g_gi_x_81;
    (&kernelContext_212)->g_gi_x_0 = &g_gi_x_81;
    threadgroup array<float, int(256)> g_gi_m_81;
    (&kernelContext_212)->g_gi_m_0 = &g_gi_m_81;
    threadgroup array<uint, int(1280)> g_gi_lo_81;
    (&kernelContext_212)->g_gi_lo_0 = &g_gi_lo_81;
    threadgroup array<uint, int(1280)> g_gi_hi_81;
    (&kernelContext_212)->g_gi_hi_0 = &g_gi_hi_81;
    uint k_54 = id_76.x;
    if(k_54 >= (params_81->chunk_count_0))
    {
        return;
    }
    uint _S1454 = body_of_0(k_54, &kernelContext_212);
    bool _S1455 = cs_struck_1(_S1454, &kernelContext_212);
    if(!_S1455)
    {
        return;
    }
    uint _S1456 = w_cs_list_0(&kernelContext_212);
    uint _S1457 = a_cs_0(_S1454, &kernelContext_212);
    uint _S1458 = atomic_load_explicit((&kernelContext_212)->atom_0+(_S1457 + 6U), memory_order_relaxed);
    uint _S1459 = _S1456 + _S1458;
    uint _S1460 = atomic_fetch_add_explicit((&kernelContext_212)->atom_0+(_S1457 + 7U), 1U, memory_order_relaxed);
    *((&kernelContext_212)->work_0+(_S1459 + _S1460)) = k_54;
    return;
}

void cs_load_0(uint k_55, uint s_22, KernelContext_0 thread* kernelContext_213)
{
    uint _S1461 = a_cs_0(s_22, kernelContext_213);
    uint _S1462 = atomic_load_explicit(kernelContext_213->atom_0+(_S1461 + 4U), memory_order_relaxed);
    bool supported_1 = _S1462 != 0U;
    bool fixed_2;
    if((kernelContext_213->info_0[k_55] & 1U) != 0U)
    {
        fixed_2 = true;
    }
    else
    {
        if(!supported_1)
        {
            uint _S1463 = atomic_load_explicit(kernelContext_213->atom_0+(_S1461 + 3U), memory_order_relaxed);
            fixed_2 = (~_S1463) == k_55;
        }
        else
        {
            fixed_2 = false;
        }
    }
    uint _S1464 = lp_body_0(s_22, kernelContext_213);
    float4 _S1465 = float4(*(kernelContext_213->lp_0+(_S1464 + 2U))) ;
    float4 _S1466 = float4(*(kernelContext_213->lp_0+(_S1464 + 3U))) ;
    uint _S1467 = 7U * s_22;
    thread Quat_0 q_31;
    thread float3 origin_8;
    structure_pose_0(s_22, _S1467, &q_31, &origin_8, kernelContext_213);
    thread Quat_0 _S1468 = q_31;
    Quat_0 _S1469 = conj_0(&_S1468);
    float3 _S1470 = _S1466.xyz * float3(_S1465.w) ;
    thread Quat_0 _S1471 = _S1469;
    float3 _S1472 = rotate_0(&_S1471, _S1470);
    float3 _S1473 = _S1465.xyz - origin_8;
    thread Quat_0 _S1474 = _S1469;
    float3 _S1475 = rotate_0(&_S1474, _S1473);
    uint _S1476 = 4U * k_55;
    float4 _S1477 = float4(*(kernelContext_213->chunks_0+_S1476)) ;
    float3 _S1478 = float3(0.0f) ;
    uint _S1479 = atomic_load_explicit(kernelContext_213->atom_0+(_S1461 + 1U), memory_order_relaxed);
    float3 f_13;
    float3 t_14;
    if(_S1479 == (k_55 + 1U))
    {
        float3 _S1480 = cross(_S1475 - _S1477.xyz, _S1472);
        f_13 = _S1472;
        t_14 = _S1480;
    }
    else
    {
        f_13 = _S1478;
        t_14 = _S1478;
    }
    float inv_mass_7 = (float4(*(kernelContext_213->bodies_0+_S1467)) ).w;
    bool _S1481;
    if(!supported_1)
    {
        _S1481 = inv_mass_7 > 0.0f;
    }
    else
    {
        _S1481 = false;
    }
    if(_S1481)
    {
        uint _S1482 = 2U * s_22;
        float3 com_2 = (float4(*(kernelContext_213->frames_0+_S1482)) ).xyz;
        Quat_0 p_22 = quat_of_0(float4(*(kernelContext_213->frames_0+(_S1482 + 1U))) );
        float3 _S1483 = (float4(*(kernelContext_213->bodies_0+(_S1467 + 2U))) ).xyz;
        thread Quat_0 _S1484 = p_22;
        Quat_0 _S1485 = conj_0(&_S1484);
        float3 _S1486 = cross(_S1475 - com_2, _S1472);
        thread Quat_0 _S1487 = _S1485;
        float3 _S1488 = rotate_0(&_S1487, _S1486);
        float3 _S1489 = _S1483 * _S1488;
        thread Quat_0 _S1490 = p_22;
        float3 _S1491 = rotate_0(&_S1490, _S1489);
        float4 _S1492 = float4(*(kernelContext_213->chunks_0+(_S1476 + 1U))) ;
        float4 _S1493 = float4(*(kernelContext_213->chunks_0+(_S1476 + 2U))) ;
        float _S1494 = _S1491.x;
        float _S1495 = _S1492.w;
        float _S1496 = _S1491.y;
        float _S1497 = _S1493.x;
        float _S1498 = _S1491.z;
        float _S1499 = _S1493.y;
        float3 t_15 = t_14 - float3(_S1492.x * _S1494 + _S1495 * _S1496 + _S1497 * _S1498, _S1495 * _S1494 + _S1492.y * _S1496 + _S1499 * _S1498, _S1497 * _S1494 + _S1499 * _S1496 + _S1492.z * _S1498);
        f_13 = f_13 - float3(_S1477.w)  * (_S1472 * float3(inv_mass_7)  + cross(_S1491, _S1477.xyz - com_2));
        t_14 = t_15;
    }
    uint _S1500 = st_f_0(k_55, 14U);
    packed_float4 device* _S1501 = kernelContext_213->lp_0+_S1500;
    float _S1502;
    if(fixed_2)
    {
        _S1502 = 1.0f;
    }
    else
    {
        _S1502 = 0.0f;
    }
    *_S1501 = packed_float4(float4(f_13, _S1502)) ;
    *(kernelContext_213->lp_0+(_S1500 + 1U)) = packed_float4(float4(t_14, 0.0f)) ;
    uint c_27 = 0U;
    for(;;)
    {
        if(c_27 < 2U)
        {
        }
        else
        {
            break;
        }
        uint _S1503 = st_x_0(k_55, 14U, c_27);
        packed_float4 _S1504 = packed_float4(float4(0.0f) ) ;
        *(kernelContext_213->lp_0+_S1503) = _S1504;
        *(kernelContext_213->lp_0+(_S1503 + 1U)) = _S1504;
        c_27 = c_27 + 1U;
    }
    uint _S1505 = st_d_0(k_55, 14U);
    packed_float4 _S1506 = packed_float4(float4(0.0f) ) ;
    *(kernelContext_213->lp_0+_S1505) = _S1506;
    *(kernelContext_213->lp_0+(_S1505 + 1U)) = _S1506;
    return;
}

void cs_break_0(uint i_25, uint s_23, KernelContext_0 thread* kernelContext_214)
{
    uint4 _S1507 = uint4(*(kernelContext_214->bonds_0+i_25)) ;
    LpBond_0 _S1508 = lp_bond_0(i_25, kernelContext_214);
    uint _S1509 = _S1507.x;
    uint _S1510 = _S1507.y;
    thread LpBond_0 _S1511 = _S1508;
    thread float3 q_lin_6;
    thread float3 q_ang_6;
    st_force_0(&_S1511, _S1509, _S1510, 14U, 0U, &q_lin_6, &q_ang_6, kernelContext_214);
    if((kernelContext_214->params_0->load_model_0) == 1U)
    {
        thread LpBond_0 _S1512 = _S1508;
        thread float3 b_lin_0;
        thread float3 b_ang_0;
        lp_force_0(&_S1512, _S1509, _S1510, 0U, &b_lin_0, &b_ang_0, kernelContext_214);
        q_lin_6 = q_lin_6 + b_lin_0;
        q_ang_6 = q_ang_6 + b_ang_0;
    }
    thread JointBond_0 _S1513 = _S1508.law_0;
    Measures_0 _S1514 = stress_measures_0(&_S1513, q_lin_6, q_ang_6);
    JointMaterial_0 _S1515 = lp_material_0(_S1508.law_0.ids_3.x, kernelContext_214);
    float _S1516 = _S1508.law_0.geom1_0.w;
    thread JointMaterial_0 _S1517 = _S1515;
    thread JointBond_0 _S1518 = _S1508.law_0;
    thread Measures_0 _S1519 = _S1514;
    float4 _S1520 = failure_indices_0(&_S1517, &_S1518, &_S1519, _S1516);
    if((max(max(_S1520.x, _S1520.y), max(_S1520.z, _S1520.w))) >= 1.0f)
    {
        uint _S1521 = w_alive_0(kernelContext_214);
        *(kernelContext_214->work_0+(_S1521 + i_25)) = 0U;
        uint _S1522 = a_dirty_0(kernelContext_214);
        uint _S1523 = atomic_fetch_or_explicit(kernelContext_214->atom_0+(_S1522 + s_23), 1U, memory_order_relaxed);
        uint _S1524 = a_counters_1(kernelContext_214);
        uint _S1525 = atomic_fetch_add_explicit(kernelContext_214->atom_0+_S1524, 1U, memory_order_relaxed);
        uint _S1526 = atomic_fetch_add_explicit(kernelContext_214->atom_0+(_S1524 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_25, kernelContext_214);
        uint _S1527 = atomic_fetch_add_explicit(kernelContext_214->atom_0+(_S1524 + 17U), 1U, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_cs_solve(uint3 group_3 [[threadgroup_position_in_grid]], uint3 thread_6 [[thread_position_in_threadgroup]], FractureParams_0 constant* params_82 [[buffer(0)]], atomic<uint> device* atom_82 [[buffer(5)]], uint device* work_82 [[buffer(4)]], uint device* sort_82 [[buffer(11)]], packed_float4 device* loads_82 [[buffer(12)]], packed_float4 device* frames_82 [[buffer(6)]], packed_float4 device* bodies_82 [[buffer(7)]], packed_float4 device* chunks_82 [[buffer(1)]], Record_natural_0 device* manifolds_82 [[buffer(10)]], packed_uint4 device* bonds_82 [[buffer(2)]], uint device* args_82 [[buffer(13)]], uint device* info_82 [[buffer(15)]], ScanParams_0 constant* scan_82 [[buffer(14)]], packed_float4 device* parts_82 [[buffer(3)]], packed_float4 device* colliders_82 [[buffer(8)]], packed_uint4 device* collider_info_82 [[buffer(9)]], packed_float4 device* view_chunks_82 [[buffer(17)]], ViewParams_0 constant* view_82 [[buffer(16)]], packed_float4 device* objects_82 [[buffer(18)]], uint device* shot_bodies_82 [[buffer(20)]], float device* lines_82 [[buffer(19)]], packed_float4 device* geometry_82 [[buffer(21)]], packed_float4 device* shots_82 [[buffer(22)]], packed_float4 device* lp_82 [[buffer(24)]], packed_float4 device* ext_85 [[buffer(23)]], packed_float4 device* engine_contacts_82 [[buffer(25)]], CrushParams_0 constant* crush_82 [[buffer(28)]], packed_float4 device* crush_rw_82 [[buffer(27)]], packed_float4 device* crush_tab_82 [[buffer(26)]])
{
    bool _S1528;
    uint j3_0;
    thread KernelContext_0 kernelContext_215;
    (&kernelContext_215)->params_0 = params_82;
    (&kernelContext_215)->atom_0 = atom_82;
    (&kernelContext_215)->work_0 = work_82;
    (&kernelContext_215)->sort_0 = sort_82;
    (&kernelContext_215)->loads_0 = loads_82;
    (&kernelContext_215)->frames_0 = frames_82;
    (&kernelContext_215)->bodies_0 = bodies_82;
    (&kernelContext_215)->chunks_0 = chunks_82;
    (&kernelContext_215)->manifolds_0 = manifolds_82;
    (&kernelContext_215)->bonds_0 = bonds_82;
    (&kernelContext_215)->args_0 = args_82;
    (&kernelContext_215)->info_0 = info_82;
    (&kernelContext_215)->scan_0 = scan_82;
    (&kernelContext_215)->parts_0 = parts_82;
    (&kernelContext_215)->colliders_0 = colliders_82;
    (&kernelContext_215)->collider_info_0 = collider_info_82;
    (&kernelContext_215)->view_chunks_0 = view_chunks_82;
    (&kernelContext_215)->view_0 = view_82;
    (&kernelContext_215)->objects_0 = objects_82;
    (&kernelContext_215)->shot_bodies_0 = shot_bodies_82;
    (&kernelContext_215)->lines_0 = lines_82;
    (&kernelContext_215)->geometry_0 = geometry_82;
    (&kernelContext_215)->shots_0 = shots_82;
    (&kernelContext_215)->lp_0 = lp_82;
    (&kernelContext_215)->ext_0 = ext_85;
    (&kernelContext_215)->engine_contacts_0 = engine_contacts_82;
    (&kernelContext_215)->crush_0 = crush_82;
    (&kernelContext_215)->crush_rw_0 = crush_rw_82;
    (&kernelContext_215)->crush_tab_0 = crush_tab_82;
    threadgroup array<uint, int(1024)> g_scan_82;
    (&kernelContext_215)->g_scan_0 = &g_scan_82;
    threadgroup array<float, int(64)> g_il_best_82;
    (&kernelContext_215)->g_il_best_0 = &g_il_best_82;
    threadgroup array<float, int(256)> g_gi_x_82;
    (&kernelContext_215)->g_gi_x_0 = &g_gi_x_82;
    threadgroup array<float, int(256)> g_gi_m_82;
    (&kernelContext_215)->g_gi_m_0 = &g_gi_m_82;
    threadgroup array<uint, int(1280)> g_gi_lo_82;
    (&kernelContext_215)->g_gi_lo_0 = &g_gi_lo_82;
    threadgroup array<uint, int(1280)> g_gi_hi_82;
    (&kernelContext_215)->g_gi_hi_0 = &g_gi_hi_82;
    uint _S1529 = w_cs_bodies_0(&kernelContext_215);
    uint device* _S1530 = (&kernelContext_215)->work_0+(_S1529 + group_3.x);
    uint s_24 = *_S1530;
    uint t_16 = thread_6.x;
    uint _S1531 = a_cs_0(*_S1530, &kernelContext_215);
    uint _S1532 = atomic_load_explicit((&kernelContext_215)->atom_0+(_S1531 + 6U), memory_order_relaxed);
    uint _S1533 = atomic_load_explicit((&kernelContext_215)->atom_0+(_S1531 + 5U), memory_order_relaxed);
    uint j_12 = t_16;
    for(;;)
    {
        if(j_12 < _S1533)
        {
        }
        else
        {
            break;
        }
        uint _S1534 = w_cs_list_0(&kernelContext_215);
        cs_load_0(*((&kernelContext_215)->work_0+(_S1534 + _S1532 + j_12)), s_24, &kernelContext_215);
        j_12 = j_12 + 256U;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint j2_1 = t_16;
    for(;;)
    {
        if(j2_1 < _S1533)
        {
        }
        else
        {
            break;
        }
        uint _S1535 = w_cs_list_0(&kernelContext_215);
        uint device* _S1536 = (&kernelContext_215)->work_0+(_S1535 + _S1532 + j2_1);
        uint k_56 = *_S1536;
        uint _S1537 = st_f_0(*_S1536, 14U);
        if(((float4(*((&kernelContext_215)->lp_0+_S1537)) ).w) == 0.0f)
        {
            bool _S1538 = lp_factor_0(k_56, &kernelContext_215);
            _S1528 = !_S1538;
        }
        else
        {
            _S1528 = false;
        }
        if(_S1528)
        {
            (*((&kernelContext_215)->lp_0+_S1537))[int(3)] = 1.0f;
            uint _S1539 = a_counters_1(&kernelContext_215);
            uint _S1540 = atomic_fetch_or_explicit((&kernelContext_215)->atom_0+(_S1539 + 3U), 64U, memory_order_relaxed);
        }
        j2_1 = j2_1 + 256U;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint sweep_0 = 0U;
    for(;;)
    {
        if(sweep_0 < ((&kernelContext_215)->params_0->cs_sweeps_0))
        {
        }
        else
        {
            break;
        }
        j3_0 = t_16;
        for(;;)
        {
            if(j3_0 < _S1533)
            {
            }
            else
            {
                break;
            }
            uint _S1541 = w_cs_list_0(&kernelContext_215);
            st_sweep_0(*((&kernelContext_215)->work_0+(_S1541 + _S1532 + j3_0)), 14U, sweep_0 % 2U, (&kernelContext_215)->params_0->cs_c1_0, (&kernelContext_215)->params_0->cs_c2_0, &kernelContext_215);
            j3_0 = j3_0 + 256U;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        sweep_0 = sweep_0 + 1U;
    }
    j3_0 = t_16;
    for(;;)
    {
        if(j3_0 < _S1533)
        {
        }
        else
        {
            break;
        }
        uint _S1542 = w_cs_list_0(&kernelContext_215);
        uint device* _S1543 = (&kernelContext_215)->work_0+(_S1542 + _S1532 + j3_0);
        uint k_57 = *_S1543;
        float4 _S1544 = float4(*((&kernelContext_215)->ext_0+((&kernelContext_215)->params_0->ext_chunks_0 + 4U * *_S1543))) ;
        uint _S1545 = (as_type<uint>((_S1544.x)));
        uint _S1546 = (as_type<uint>((_S1544.y)));
        uint e_8 = 0U;
        for(;;)
        {
            if(e_8 < _S1546)
            {
            }
            else
            {
                break;
            }
            uint _S1547 = adj_bond_0(_S1545 + e_8, &kernelContext_215);
            if(((uint4(*((&kernelContext_215)->bonds_0+_S1547)) ).x) == k_57)
            {
                uint _S1548 = w_alive_0(&kernelContext_215);
                _S1528 = (*((&kernelContext_215)->work_0+(_S1548 + _S1547))) != 0U;
            }
            else
            {
                _S1528 = false;
            }
            if(_S1528)
            {
                cs_break_0(_S1547, s_24, &kernelContext_215);
            }
            e_8 = e_8 + 1U;
        }
        j3_0 = j3_0 + 256U;
    }
    return;
}

[[kernel]] void fr_gp_pieces(uint3 id_77 [[thread_position_in_grid]], FractureParams_0 constant* params_83 [[buffer(0)]], atomic<uint> device* atom_83 [[buffer(5)]], uint device* work_83 [[buffer(4)]], uint device* sort_83 [[buffer(11)]], packed_float4 device* loads_83 [[buffer(12)]], packed_float4 device* frames_83 [[buffer(6)]], packed_float4 device* bodies_83 [[buffer(7)]], packed_float4 device* chunks_83 [[buffer(1)]], Record_natural_0 device* manifolds_83 [[buffer(10)]], packed_uint4 device* bonds_83 [[buffer(2)]], uint device* args_83 [[buffer(13)]], uint device* info_83 [[buffer(15)]], ScanParams_0 constant* scan_83 [[buffer(14)]], packed_float4 device* parts_83 [[buffer(3)]], packed_float4 device* colliders_83 [[buffer(8)]], packed_uint4 device* collider_info_83 [[buffer(9)]], packed_float4 device* view_chunks_83 [[buffer(17)]], ViewParams_0 constant* view_83 [[buffer(16)]], packed_float4 device* objects_83 [[buffer(18)]], uint device* shot_bodies_83 [[buffer(20)]], float device* lines_83 [[buffer(19)]], packed_float4 device* geometry_83 [[buffer(21)]], packed_float4 device* shots_83 [[buffer(22)]], packed_float4 device* lp_83 [[buffer(24)]], packed_float4 device* ext_86 [[buffer(23)]], packed_float4 device* engine_contacts_83 [[buffer(25)]], CrushParams_0 constant* crush_83 [[buffer(28)]], packed_float4 device* crush_rw_83 [[buffer(27)]], packed_float4 device* crush_tab_83 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_216;
    (&kernelContext_216)->params_0 = params_83;
    (&kernelContext_216)->atom_0 = atom_83;
    (&kernelContext_216)->work_0 = work_83;
    (&kernelContext_216)->sort_0 = sort_83;
    (&kernelContext_216)->loads_0 = loads_83;
    (&kernelContext_216)->frames_0 = frames_83;
    (&kernelContext_216)->bodies_0 = bodies_83;
    (&kernelContext_216)->chunks_0 = chunks_83;
    (&kernelContext_216)->manifolds_0 = manifolds_83;
    (&kernelContext_216)->bonds_0 = bonds_83;
    (&kernelContext_216)->args_0 = args_83;
    (&kernelContext_216)->info_0 = info_83;
    (&kernelContext_216)->scan_0 = scan_83;
    (&kernelContext_216)->parts_0 = parts_83;
    (&kernelContext_216)->colliders_0 = colliders_83;
    (&kernelContext_216)->collider_info_0 = collider_info_83;
    (&kernelContext_216)->view_chunks_0 = view_chunks_83;
    (&kernelContext_216)->view_0 = view_83;
    (&kernelContext_216)->objects_0 = objects_83;
    (&kernelContext_216)->shot_bodies_0 = shot_bodies_83;
    (&kernelContext_216)->lines_0 = lines_83;
    (&kernelContext_216)->geometry_0 = geometry_83;
    (&kernelContext_216)->shots_0 = shots_83;
    (&kernelContext_216)->lp_0 = lp_83;
    (&kernelContext_216)->ext_0 = ext_86;
    (&kernelContext_216)->engine_contacts_0 = engine_contacts_83;
    (&kernelContext_216)->crush_0 = crush_83;
    (&kernelContext_216)->crush_rw_0 = crush_rw_83;
    (&kernelContext_216)->crush_tab_0 = crush_tab_83;
    threadgroup array<uint, int(1024)> g_scan_83;
    (&kernelContext_216)->g_scan_0 = &g_scan_83;
    threadgroup array<float, int(64)> g_il_best_83;
    (&kernelContext_216)->g_il_best_0 = &g_il_best_83;
    threadgroup array<float, int(256)> g_gi_x_83;
    (&kernelContext_216)->g_gi_x_0 = &g_gi_x_83;
    threadgroup array<float, int(256)> g_gi_m_83;
    (&kernelContext_216)->g_gi_m_0 = &g_gi_m_83;
    threadgroup array<uint, int(1280)> g_gi_lo_83;
    (&kernelContext_216)->g_gi_lo_0 = &g_gi_lo_83;
    threadgroup array<uint, int(1280)> g_gi_hi_83;
    (&kernelContext_216)->g_gi_hi_0 = &g_gi_hi_83;
    uint k_58 = id_77.x;
    if(k_58 >= (params_83->chunk_count_0))
    {
        return;
    }
    uint _S1549 = w_carry_0(&kernelContext_216);
    uint device* _S1550 = (&kernelContext_216)->work_0+(_S1549 + k_58);
    uint mark_0 = *_S1550;
    bool _S1551;
    if((*_S1550) != 0U)
    {
        _S1551 = (mark_0 & 2147483648U) != 0U;
    }
    else
    {
        _S1551 = false;
    }
    if(_S1551)
    {
        uint _S1552 = body_of_0(k_58, &kernelContext_216);
        uint _S1553 = a_il_0(_S1552, &kernelContext_216);
        atomic_store_explicit((&kernelContext_216)->atom_0+_S1553, 1U, memory_order_relaxed);
    }
    return;
}

bool gp_plug_chunk_0(uint k_59, uint mark_1, KernelContext_0 thread* kernelContext_217)
{
    uint _S1554 = body_of_0(k_59, kernelContext_217);
    bool _S1555;
    if((mark_1 & 2147483648U) == 0U)
    {
        uint _S1556 = a_il_0(_S1554, kernelContext_217);
        uint _S1557 = atomic_load_explicit(kernelContext_217->atom_0+_S1556, memory_order_relaxed);
        _S1555 = _S1557 == 0U;
    }
    else
    {
        _S1555 = false;
    }
    if(_S1555)
    {
        _S1555 = ((float4(*(kernelContext_217->bodies_0+7U * _S1554)) ).w) > 0.0f;
    }
    else
    {
        _S1555 = false;
    }
    return _S1555;
}

[[kernel]] void fr_gp_mass(uint3 id_78 [[thread_position_in_grid]], FractureParams_0 constant* params_84 [[buffer(0)]], atomic<uint> device* atom_84 [[buffer(5)]], uint device* work_84 [[buffer(4)]], uint device* sort_84 [[buffer(11)]], packed_float4 device* loads_84 [[buffer(12)]], packed_float4 device* frames_84 [[buffer(6)]], packed_float4 device* bodies_84 [[buffer(7)]], packed_float4 device* chunks_84 [[buffer(1)]], Record_natural_0 device* manifolds_84 [[buffer(10)]], packed_uint4 device* bonds_84 [[buffer(2)]], uint device* args_84 [[buffer(13)]], uint device* info_84 [[buffer(15)]], ScanParams_0 constant* scan_84 [[buffer(14)]], packed_float4 device* parts_84 [[buffer(3)]], packed_float4 device* colliders_84 [[buffer(8)]], packed_uint4 device* collider_info_84 [[buffer(9)]], packed_float4 device* view_chunks_84 [[buffer(17)]], ViewParams_0 constant* view_84 [[buffer(16)]], packed_float4 device* objects_84 [[buffer(18)]], uint device* shot_bodies_84 [[buffer(20)]], float device* lines_84 [[buffer(19)]], packed_float4 device* geometry_84 [[buffer(21)]], packed_float4 device* shots_84 [[buffer(22)]], packed_float4 device* lp_84 [[buffer(24)]], packed_float4 device* ext_87 [[buffer(23)]], packed_float4 device* engine_contacts_84 [[buffer(25)]], CrushParams_0 constant* crush_84 [[buffer(28)]], packed_float4 device* crush_rw_84 [[buffer(27)]], packed_float4 device* crush_tab_84 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_218;
    (&kernelContext_218)->params_0 = params_84;
    (&kernelContext_218)->atom_0 = atom_84;
    (&kernelContext_218)->work_0 = work_84;
    (&kernelContext_218)->sort_0 = sort_84;
    (&kernelContext_218)->loads_0 = loads_84;
    (&kernelContext_218)->frames_0 = frames_84;
    (&kernelContext_218)->bodies_0 = bodies_84;
    (&kernelContext_218)->chunks_0 = chunks_84;
    (&kernelContext_218)->manifolds_0 = manifolds_84;
    (&kernelContext_218)->bonds_0 = bonds_84;
    (&kernelContext_218)->args_0 = args_84;
    (&kernelContext_218)->info_0 = info_84;
    (&kernelContext_218)->scan_0 = scan_84;
    (&kernelContext_218)->parts_0 = parts_84;
    (&kernelContext_218)->colliders_0 = colliders_84;
    (&kernelContext_218)->collider_info_0 = collider_info_84;
    (&kernelContext_218)->view_chunks_0 = view_chunks_84;
    (&kernelContext_218)->view_0 = view_84;
    (&kernelContext_218)->objects_0 = objects_84;
    (&kernelContext_218)->shot_bodies_0 = shot_bodies_84;
    (&kernelContext_218)->lines_0 = lines_84;
    (&kernelContext_218)->geometry_0 = geometry_84;
    (&kernelContext_218)->shots_0 = shots_84;
    (&kernelContext_218)->lp_0 = lp_84;
    (&kernelContext_218)->ext_0 = ext_87;
    (&kernelContext_218)->engine_contacts_0 = engine_contacts_84;
    (&kernelContext_218)->crush_0 = crush_84;
    (&kernelContext_218)->crush_rw_0 = crush_rw_84;
    (&kernelContext_218)->crush_tab_0 = crush_tab_84;
    threadgroup array<uint, int(1024)> g_scan_84;
    (&kernelContext_218)->g_scan_0 = &g_scan_84;
    threadgroup array<float, int(64)> g_il_best_84;
    (&kernelContext_218)->g_il_best_0 = &g_il_best_84;
    threadgroup array<float, int(256)> g_gi_x_84;
    (&kernelContext_218)->g_gi_x_0 = &g_gi_x_84;
    threadgroup array<float, int(256)> g_gi_m_84;
    (&kernelContext_218)->g_gi_m_0 = &g_gi_m_84;
    threadgroup array<uint, int(1280)> g_gi_lo_84;
    (&kernelContext_218)->g_gi_lo_0 = &g_gi_lo_84;
    threadgroup array<uint, int(1280)> g_gi_hi_84;
    (&kernelContext_218)->g_gi_hi_0 = &g_gi_hi_84;
    uint k_60 = id_78.x;
    if(k_60 >= (params_84->chunk_count_0))
    {
        return;
    }
    uint _S1558 = w_carry_0(&kernelContext_218);
    uint device* _S1559 = (&kernelContext_218)->work_0+(_S1558 + k_60);
    uint mark_2 = *_S1559;
    if((*_S1559) == 0U)
    {
        return;
    }
    uint s_25 = (mark_2 & 1073741823U) - 1U;
    bool _S1560 = gp_plug_chunk_0(k_60, mark_2, &kernelContext_218);
    if(_S1560)
    {
        uint _S1561 = a_il_0(s_25, &kernelContext_218);
        add64_0(_S1561 + 2U, (float4(*((&kernelContext_218)->chunks_0+4U * k_60)) ).w, (&kernelContext_218)->params_0->scale_m_0, &kernelContext_218);
    }
    uint _S1562 = a_cs_0(s_25, &kernelContext_218);
    uint _S1563 = atomic_load_explicit((&kernelContext_218)->atom_0+(_S1562 + 1U), memory_order_relaxed);
    bool _S1564;
    if(k_60 == (_S1563 - 1U))
    {
        _S1564 = _S1560;
    }
    else
    {
        _S1564 = false;
    }
    if(_S1564)
    {
        uint _S1565 = a_il_0(s_25, &kernelContext_218);
        uint _S1566 = atomic_fetch_or_explicit((&kernelContext_218)->atom_0+(_S1565 + 1U), 1U, memory_order_relaxed);
    }
    if((mark_2 & 1073741824U) != 0U)
    {
        _S1564 = !_S1560;
    }
    else
    {
        _S1564 = false;
    }
    if(_S1564)
    {
        uint _S1567 = a_il_0(s_25, &kernelContext_218);
        uint _S1568 = atomic_fetch_or_explicit((&kernelContext_218)->atom_0+(_S1567 + 1U), 2U, memory_order_relaxed);
    }
    return;
}

bool gp_exchange_0(uint s_26, float3 thread* d_26, float3 thread* v_wall_2, float thread* v_r_2, float thread* closing_2, KernelContext_0 thread* kernelContext_219)
{
    uint _S1569 = lp_body_0(s_26, kernelContext_219);
    *d_26 = to_rubble_0((float4(*(kernelContext_219->lp_0+(_S1569 + 3U))) ).xyz);
    float3 _S1570 = (float4(*(kernelContext_219->lp_0+_S1569)) ).xyz;
    *v_wall_2 = _S1570;
    float m_s_0 = (float4(*(kernelContext_219->lp_0+(_S1569 + 5U))) ).z;
    uint _S1571 = a_il_0(s_26, kernelContext_219);
    float _S1572 = read64_0(_S1571 + 2U, kernelContext_219->params_0->scale_m_0, kernelContext_219);
    float _S1573 = max(dot((float4(*(kernelContext_219->bodies_0+(7U * (as_type<uint>(((float4(*(kernelContext_219->lp_0+(_S1569 + 4U))) ).w))) + 3U))) ).xyz - _S1570, *d_26), 0.0f);
    *closing_2 = _S1573;
    *v_r_2 = m_s_0 * _S1573 / (m_s_0 + _S1572);
    uint _S1574 = atomic_load_explicit(kernelContext_219->atom_0+(_S1571 + 1U), memory_order_relaxed);
    bool _S1575;
    if(_S1574 == 1U)
    {
        _S1575 = _S1572 > 0.0f;
    }
    else
    {
        _S1575 = false;
    }
    return _S1575;
}

[[kernel]] void fr_gp_carry(uint3 id_79 [[thread_position_in_grid]], FractureParams_0 constant* params_85 [[buffer(0)]], atomic<uint> device* atom_85 [[buffer(5)]], uint device* work_85 [[buffer(4)]], uint device* sort_85 [[buffer(11)]], packed_float4 device* loads_85 [[buffer(12)]], packed_float4 device* frames_85 [[buffer(6)]], packed_float4 device* bodies_85 [[buffer(7)]], packed_float4 device* chunks_85 [[buffer(1)]], Record_natural_0 device* manifolds_85 [[buffer(10)]], packed_uint4 device* bonds_85 [[buffer(2)]], uint device* args_85 [[buffer(13)]], uint device* info_85 [[buffer(15)]], ScanParams_0 constant* scan_85 [[buffer(14)]], packed_float4 device* parts_85 [[buffer(3)]], packed_float4 device* colliders_85 [[buffer(8)]], packed_uint4 device* collider_info_85 [[buffer(9)]], packed_float4 device* view_chunks_85 [[buffer(17)]], ViewParams_0 constant* view_85 [[buffer(16)]], packed_float4 device* objects_85 [[buffer(18)]], uint device* shot_bodies_85 [[buffer(20)]], float device* lines_85 [[buffer(19)]], packed_float4 device* geometry_85 [[buffer(21)]], packed_float4 device* shots_85 [[buffer(22)]], packed_float4 device* lp_85 [[buffer(24)]], packed_float4 device* ext_88 [[buffer(23)]], packed_float4 device* engine_contacts_85 [[buffer(25)]], CrushParams_0 constant* crush_85 [[buffer(28)]], packed_float4 device* crush_rw_85 [[buffer(27)]], packed_float4 device* crush_tab_85 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_220;
    (&kernelContext_220)->params_0 = params_85;
    (&kernelContext_220)->atom_0 = atom_85;
    (&kernelContext_220)->work_0 = work_85;
    (&kernelContext_220)->sort_0 = sort_85;
    (&kernelContext_220)->loads_0 = loads_85;
    (&kernelContext_220)->frames_0 = frames_85;
    (&kernelContext_220)->bodies_0 = bodies_85;
    (&kernelContext_220)->chunks_0 = chunks_85;
    (&kernelContext_220)->manifolds_0 = manifolds_85;
    (&kernelContext_220)->bonds_0 = bonds_85;
    (&kernelContext_220)->args_0 = args_85;
    (&kernelContext_220)->info_0 = info_85;
    (&kernelContext_220)->scan_0 = scan_85;
    (&kernelContext_220)->parts_0 = parts_85;
    (&kernelContext_220)->colliders_0 = colliders_85;
    (&kernelContext_220)->collider_info_0 = collider_info_85;
    (&kernelContext_220)->view_chunks_0 = view_chunks_85;
    (&kernelContext_220)->view_0 = view_85;
    (&kernelContext_220)->objects_0 = objects_85;
    (&kernelContext_220)->shot_bodies_0 = shot_bodies_85;
    (&kernelContext_220)->lines_0 = lines_85;
    (&kernelContext_220)->geometry_0 = geometry_85;
    (&kernelContext_220)->shots_0 = shots_85;
    (&kernelContext_220)->lp_0 = lp_85;
    (&kernelContext_220)->ext_0 = ext_88;
    (&kernelContext_220)->engine_contacts_0 = engine_contacts_85;
    (&kernelContext_220)->crush_0 = crush_85;
    (&kernelContext_220)->crush_rw_0 = crush_rw_85;
    (&kernelContext_220)->crush_tab_0 = crush_tab_85;
    threadgroup array<uint, int(1024)> g_scan_85;
    (&kernelContext_220)->g_scan_0 = &g_scan_85;
    threadgroup array<float, int(64)> g_il_best_85;
    (&kernelContext_220)->g_il_best_0 = &g_il_best_85;
    threadgroup array<float, int(256)> g_gi_x_85;
    (&kernelContext_220)->g_gi_x_0 = &g_gi_x_85;
    threadgroup array<float, int(256)> g_gi_m_85;
    (&kernelContext_220)->g_gi_m_0 = &g_gi_m_85;
    threadgroup array<uint, int(1280)> g_gi_lo_85;
    (&kernelContext_220)->g_gi_lo_0 = &g_gi_lo_85;
    threadgroup array<uint, int(1280)> g_gi_hi_85;
    (&kernelContext_220)->g_gi_hi_0 = &g_gi_hi_85;
    uint k_61 = id_79.x;
    if(k_61 >= (params_85->chunk_count_0))
    {
        return;
    }
    uint _S1576 = w_carry_0(&kernelContext_220);
    uint device* _S1577 = (&kernelContext_220)->work_0+(_S1576 + k_61);
    uint mark_3 = *_S1577;
    bool _S1578;
    if((*_S1577) == 0U)
    {
        _S1578 = true;
    }
    else
    {
        bool _S1579 = gp_plug_chunk_0(k_61, mark_3, &kernelContext_220);
        _S1578 = !_S1579;
    }
    if(_S1578)
    {
        return;
    }
    thread float3 d_27;
    thread float3 v_wall_3;
    thread float v_r_3;
    thread float closing_3;
    bool _S1580 = gp_exchange_0((mark_3 & 1073741823U) - 1U, &d_27, &v_wall_3, &v_r_3, &closing_3, &kernelContext_220);
    if(!_S1580)
    {
        return;
    }
    uint _S1581 = body_of_0(k_61, &kernelContext_220);
    uint region_6 = 0U;
    for(;;)
    {
        if(region_6 < 2U)
        {
        }
        else
        {
            break;
        }
        (*((&kernelContext_220)->bodies_0+(7U * (_S1581 + region_6 * (&kernelContext_220)->params_0->max_bodies_0) + 3U))).xyz = v_wall_3 + d_27 * float3(v_r_3) ;
        region_6 = region_6 + 1U;
    }
    return;
}

[[kernel]] void fr_gp_striker(uint3 id_80 [[thread_position_in_grid]], FractureParams_0 constant* params_86 [[buffer(0)]], atomic<uint> device* atom_86 [[buffer(5)]], uint device* work_86 [[buffer(4)]], uint device* sort_86 [[buffer(11)]], packed_float4 device* loads_86 [[buffer(12)]], packed_float4 device* frames_86 [[buffer(6)]], packed_float4 device* bodies_86 [[buffer(7)]], packed_float4 device* chunks_86 [[buffer(1)]], Record_natural_0 device* manifolds_86 [[buffer(10)]], packed_uint4 device* bonds_86 [[buffer(2)]], uint device* args_86 [[buffer(13)]], uint device* info_86 [[buffer(15)]], ScanParams_0 constant* scan_86 [[buffer(14)]], packed_float4 device* parts_86 [[buffer(3)]], packed_float4 device* colliders_86 [[buffer(8)]], packed_uint4 device* collider_info_86 [[buffer(9)]], packed_float4 device* view_chunks_86 [[buffer(17)]], ViewParams_0 constant* view_86 [[buffer(16)]], packed_float4 device* objects_86 [[buffer(18)]], uint device* shot_bodies_86 [[buffer(20)]], float device* lines_86 [[buffer(19)]], packed_float4 device* geometry_86 [[buffer(21)]], packed_float4 device* shots_86 [[buffer(22)]], packed_float4 device* lp_86 [[buffer(24)]], packed_float4 device* ext_89 [[buffer(23)]], packed_float4 device* engine_contacts_86 [[buffer(25)]], CrushParams_0 constant* crush_86 [[buffer(28)]], packed_float4 device* crush_rw_86 [[buffer(27)]], packed_float4 device* crush_tab_86 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_221;
    (&kernelContext_221)->params_0 = params_86;
    (&kernelContext_221)->atom_0 = atom_86;
    (&kernelContext_221)->work_0 = work_86;
    (&kernelContext_221)->sort_0 = sort_86;
    (&kernelContext_221)->loads_0 = loads_86;
    (&kernelContext_221)->frames_0 = frames_86;
    (&kernelContext_221)->bodies_0 = bodies_86;
    (&kernelContext_221)->chunks_0 = chunks_86;
    (&kernelContext_221)->manifolds_0 = manifolds_86;
    (&kernelContext_221)->bonds_0 = bonds_86;
    (&kernelContext_221)->args_0 = args_86;
    (&kernelContext_221)->info_0 = info_86;
    (&kernelContext_221)->scan_0 = scan_86;
    (&kernelContext_221)->parts_0 = parts_86;
    (&kernelContext_221)->colliders_0 = colliders_86;
    (&kernelContext_221)->collider_info_0 = collider_info_86;
    (&kernelContext_221)->view_chunks_0 = view_chunks_86;
    (&kernelContext_221)->view_0 = view_86;
    (&kernelContext_221)->objects_0 = objects_86;
    (&kernelContext_221)->shot_bodies_0 = shot_bodies_86;
    (&kernelContext_221)->lines_0 = lines_86;
    (&kernelContext_221)->geometry_0 = geometry_86;
    (&kernelContext_221)->shots_0 = shots_86;
    (&kernelContext_221)->lp_0 = lp_86;
    (&kernelContext_221)->ext_0 = ext_89;
    (&kernelContext_221)->engine_contacts_0 = engine_contacts_86;
    (&kernelContext_221)->crush_0 = crush_86;
    (&kernelContext_221)->crush_rw_0 = crush_rw_86;
    (&kernelContext_221)->crush_tab_0 = crush_tab_86;
    threadgroup array<uint, int(1024)> g_scan_86;
    (&kernelContext_221)->g_scan_0 = &g_scan_86;
    threadgroup array<float, int(64)> g_il_best_86;
    (&kernelContext_221)->g_il_best_0 = &g_il_best_86;
    threadgroup array<float, int(256)> g_gi_x_86;
    (&kernelContext_221)->g_gi_x_0 = &g_gi_x_86;
    threadgroup array<float, int(256)> g_gi_m_86;
    (&kernelContext_221)->g_gi_m_0 = &g_gi_m_86;
    threadgroup array<uint, int(1280)> g_gi_lo_86;
    (&kernelContext_221)->g_gi_lo_0 = &g_gi_lo_86;
    threadgroup array<uint, int(1280)> g_gi_hi_86;
    (&kernelContext_221)->g_gi_hi_0 = &g_gi_hi_86;
    uint _S1582 = id_80.x;
    uint _S1583 = a_counters_1(&kernelContext_221);
    uint _S1584 = atomic_load_explicit((&kernelContext_221)->atom_0+(_S1583 + 18U), memory_order_relaxed);
    if(_S1582 >= _S1584)
    {
        return;
    }
    uint _S1585 = w_cs_bodies_0(&kernelContext_221);
    uint device* _S1586 = (&kernelContext_221)->work_0+(_S1585 + _S1582);
    uint s_27 = *_S1586;
    thread float3 d_28;
    thread float3 v_wall_4;
    thread float v_r_4;
    thread float closing_4;
    bool _S1587 = gp_exchange_0(*_S1586, &d_28, &v_wall_4, &v_r_4, &closing_4, &kernelContext_221);
    if(!_S1587)
    {
        return;
    }
    uint _S1588 = lp_body_0(s_27, &kernelContext_221);
    uint sb_2 = (as_type<uint>(((float4(*((&kernelContext_221)->lp_0+(_S1588 + 4U))) ).w)));
    uint _S1589 = 7U * sb_2;
    float3 _S1590 = (float4(*((&kernelContext_221)->bodies_0+(_S1589 + 3U))) ).xyz + d_28 * float3((v_r_4 - closing_4)) ;
    float3 _S1591 = (float4(*((&kernelContext_221)->bodies_0+_S1589)) ).xyz + d_28 * float3(((closing_4 - v_r_4) * clamp((float4(*((&kernelContext_221)->lp_0+(_S1588 + 5U))) ).w, 0.0f, (&kernelContext_221)->params_0->dt_0))) ;
    uint region_7 = 0U;
    for(;;)
    {
        if(region_7 < 2U)
        {
        }
        else
        {
            break;
        }
        uint at_23 = 7U * (sb_2 + region_7 * (&kernelContext_221)->params_0->max_bodies_0);
        (*((&kernelContext_221)->bodies_0+at_23)).xyz = _S1591;
        (*((&kernelContext_221)->bodies_0+(at_23 + 3U))).xyz = _S1590;
        region_7 = region_7 + 1U;
    }
    return;
}

[[kernel]] void fr_gp_clean(uint3 id_81 [[thread_position_in_grid]], FractureParams_0 constant* params_87 [[buffer(0)]], atomic<uint> device* atom_87 [[buffer(5)]], uint device* work_87 [[buffer(4)]], uint device* sort_87 [[buffer(11)]], packed_float4 device* loads_87 [[buffer(12)]], packed_float4 device* frames_87 [[buffer(6)]], packed_float4 device* bodies_87 [[buffer(7)]], packed_float4 device* chunks_87 [[buffer(1)]], Record_natural_0 device* manifolds_87 [[buffer(10)]], packed_uint4 device* bonds_87 [[buffer(2)]], uint device* args_87 [[buffer(13)]], uint device* info_87 [[buffer(15)]], ScanParams_0 constant* scan_87 [[buffer(14)]], packed_float4 device* parts_87 [[buffer(3)]], packed_float4 device* colliders_87 [[buffer(8)]], packed_uint4 device* collider_info_87 [[buffer(9)]], packed_float4 device* view_chunks_87 [[buffer(17)]], ViewParams_0 constant* view_87 [[buffer(16)]], packed_float4 device* objects_87 [[buffer(18)]], uint device* shot_bodies_87 [[buffer(20)]], float device* lines_87 [[buffer(19)]], packed_float4 device* geometry_87 [[buffer(21)]], packed_float4 device* shots_87 [[buffer(22)]], packed_float4 device* lp_87 [[buffer(24)]], packed_float4 device* ext_90 [[buffer(23)]], packed_float4 device* engine_contacts_87 [[buffer(25)]], CrushParams_0 constant* crush_87 [[buffer(28)]], packed_float4 device* crush_rw_87 [[buffer(27)]], packed_float4 device* crush_tab_87 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_222;
    (&kernelContext_222)->params_0 = params_87;
    (&kernelContext_222)->atom_0 = atom_87;
    (&kernelContext_222)->work_0 = work_87;
    (&kernelContext_222)->sort_0 = sort_87;
    (&kernelContext_222)->loads_0 = loads_87;
    (&kernelContext_222)->frames_0 = frames_87;
    (&kernelContext_222)->bodies_0 = bodies_87;
    (&kernelContext_222)->chunks_0 = chunks_87;
    (&kernelContext_222)->manifolds_0 = manifolds_87;
    (&kernelContext_222)->bonds_0 = bonds_87;
    (&kernelContext_222)->args_0 = args_87;
    (&kernelContext_222)->info_0 = info_87;
    (&kernelContext_222)->scan_0 = scan_87;
    (&kernelContext_222)->parts_0 = parts_87;
    (&kernelContext_222)->colliders_0 = colliders_87;
    (&kernelContext_222)->collider_info_0 = collider_info_87;
    (&kernelContext_222)->view_chunks_0 = view_chunks_87;
    (&kernelContext_222)->view_0 = view_87;
    (&kernelContext_222)->objects_0 = objects_87;
    (&kernelContext_222)->shot_bodies_0 = shot_bodies_87;
    (&kernelContext_222)->lines_0 = lines_87;
    (&kernelContext_222)->geometry_0 = geometry_87;
    (&kernelContext_222)->shots_0 = shots_87;
    (&kernelContext_222)->lp_0 = lp_87;
    (&kernelContext_222)->ext_0 = ext_90;
    (&kernelContext_222)->engine_contacts_0 = engine_contacts_87;
    (&kernelContext_222)->crush_0 = crush_87;
    (&kernelContext_222)->crush_rw_0 = crush_rw_87;
    (&kernelContext_222)->crush_tab_0 = crush_tab_87;
    threadgroup array<uint, int(1024)> g_scan_87;
    (&kernelContext_222)->g_scan_0 = &g_scan_87;
    threadgroup array<float, int(64)> g_il_best_87;
    (&kernelContext_222)->g_il_best_0 = &g_il_best_87;
    threadgroup array<float, int(256)> g_gi_x_87;
    (&kernelContext_222)->g_gi_x_0 = &g_gi_x_87;
    threadgroup array<float, int(256)> g_gi_m_87;
    (&kernelContext_222)->g_gi_m_0 = &g_gi_m_87;
    threadgroup array<uint, int(1280)> g_gi_lo_87;
    (&kernelContext_222)->g_gi_lo_0 = &g_gi_lo_87;
    threadgroup array<uint, int(1280)> g_gi_hi_87;
    (&kernelContext_222)->g_gi_hi_0 = &g_gi_hi_87;
    uint k_62 = id_81.x;
    if(k_62 >= (params_87->chunk_count_0))
    {
        return;
    }
    uint _S1592 = w_carry_0(&kernelContext_222);
    uint _S1593 = _S1592 + k_62;
    uint device* _S1594 = (&kernelContext_222)->work_0+_S1593;
    uint mark_4 = *_S1594;
    if((*_S1594) == 0U)
    {
        return;
    }
    *((&kernelContext_222)->work_0+_S1593) = 0U;
    uint _S1595 = body_of_0(k_62, &kernelContext_222);
    uint _S1596 = a_il_0(_S1595, &kernelContext_222);
    atomic_store_explicit((&kernelContext_222)->atom_0+_S1596, 0U, memory_order_relaxed);
    uint s_28 = (mark_4 & 1073741823U) - 1U;
    uint w_9 = 1U;
    for(;;)
    {
        if(w_9 < 6U)
        {
        }
        else
        {
            break;
        }
        uint _S1597 = a_il_0(s_28, &kernelContext_222);
        atomic_store_explicit((&kernelContext_222)->atom_0+(_S1597 + w_9), 0U, memory_order_relaxed);
        w_9 = w_9 + 1U;
    }
    uint _S1598 = lp_body_0(s_28, &kernelContext_222);
    *((&kernelContext_222)->lp_0+_S1598) = packed_float4(float4(0.0f) ) ;
    return;
}

[[kernel]] void fr_gi_begin(uint3 id_82 [[thread_position_in_grid]], FractureParams_0 constant* params_88 [[buffer(0)]], atomic<uint> device* atom_88 [[buffer(5)]], uint device* work_88 [[buffer(4)]], uint device* sort_88 [[buffer(11)]], packed_float4 device* loads_88 [[buffer(12)]], packed_float4 device* frames_88 [[buffer(6)]], packed_float4 device* bodies_88 [[buffer(7)]], packed_float4 device* chunks_88 [[buffer(1)]], Record_natural_0 device* manifolds_88 [[buffer(10)]], packed_uint4 device* bonds_88 [[buffer(2)]], uint device* args_88 [[buffer(13)]], uint device* info_88 [[buffer(15)]], ScanParams_0 constant* scan_88 [[buffer(14)]], packed_float4 device* parts_88 [[buffer(3)]], packed_float4 device* colliders_88 [[buffer(8)]], packed_uint4 device* collider_info_88 [[buffer(9)]], packed_float4 device* view_chunks_88 [[buffer(17)]], ViewParams_0 constant* view_88 [[buffer(16)]], packed_float4 device* objects_88 [[buffer(18)]], uint device* shot_bodies_88 [[buffer(20)]], float device* lines_88 [[buffer(19)]], packed_float4 device* geometry_88 [[buffer(21)]], packed_float4 device* shots_88 [[buffer(22)]], packed_float4 device* lp_88 [[buffer(24)]], packed_float4 device* ext_91 [[buffer(23)]], packed_float4 device* engine_contacts_88 [[buffer(25)]], CrushParams_0 constant* crush_88 [[buffer(28)]], packed_float4 device* crush_rw_88 [[buffer(27)]], packed_float4 device* crush_tab_88 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_223;
    (&kernelContext_223)->params_0 = params_88;
    (&kernelContext_223)->atom_0 = atom_88;
    (&kernelContext_223)->work_0 = work_88;
    (&kernelContext_223)->sort_0 = sort_88;
    (&kernelContext_223)->loads_0 = loads_88;
    (&kernelContext_223)->frames_0 = frames_88;
    (&kernelContext_223)->bodies_0 = bodies_88;
    (&kernelContext_223)->chunks_0 = chunks_88;
    (&kernelContext_223)->manifolds_0 = manifolds_88;
    (&kernelContext_223)->bonds_0 = bonds_88;
    (&kernelContext_223)->args_0 = args_88;
    (&kernelContext_223)->info_0 = info_88;
    (&kernelContext_223)->scan_0 = scan_88;
    (&kernelContext_223)->parts_0 = parts_88;
    (&kernelContext_223)->colliders_0 = colliders_88;
    (&kernelContext_223)->collider_info_0 = collider_info_88;
    (&kernelContext_223)->view_chunks_0 = view_chunks_88;
    (&kernelContext_223)->view_0 = view_88;
    (&kernelContext_223)->objects_0 = objects_88;
    (&kernelContext_223)->shot_bodies_0 = shot_bodies_88;
    (&kernelContext_223)->lines_0 = lines_88;
    (&kernelContext_223)->geometry_0 = geometry_88;
    (&kernelContext_223)->shots_0 = shots_88;
    (&kernelContext_223)->lp_0 = lp_88;
    (&kernelContext_223)->ext_0 = ext_91;
    (&kernelContext_223)->engine_contacts_0 = engine_contacts_88;
    (&kernelContext_223)->crush_0 = crush_88;
    (&kernelContext_223)->crush_rw_0 = crush_rw_88;
    (&kernelContext_223)->crush_tab_0 = crush_tab_88;
    threadgroup array<uint, int(1024)> g_scan_88;
    (&kernelContext_223)->g_scan_0 = &g_scan_88;
    threadgroup array<float, int(64)> g_il_best_88;
    (&kernelContext_223)->g_il_best_0 = &g_il_best_88;
    threadgroup array<float, int(256)> g_gi_x_88;
    (&kernelContext_223)->g_gi_x_0 = &g_gi_x_88;
    threadgroup array<float, int(256)> g_gi_m_88;
    (&kernelContext_223)->g_gi_m_0 = &g_gi_m_88;
    threadgroup array<uint, int(1280)> g_gi_lo_88;
    (&kernelContext_223)->g_gi_lo_0 = &g_gi_lo_88;
    threadgroup array<uint, int(1280)> g_gi_hi_88;
    (&kernelContext_223)->g_gi_hi_0 = &g_gi_hi_88;
    uint _S1599 = a_counters_1(&kernelContext_223);
    atomic_store_explicit((&kernelContext_223)->atom_0+(_S1599 + 18U), 0U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_223)->atom_0+(_S1599 + 19U), 0U, memory_order_relaxed);
    return;
}

void gi_acc_0(uint thread* lo_7, uint thread* hi_7, float value_4)
{
    float x_8 = round(value_4 * 1.073741824e+09f);
    float x_9;
    if(!((abs(x_8)) < 3.99999993722699776e+18f))
    {
        x_9 = 0.0f;
    }
    else
    {
        x_9 = x_8;
    }
    float u_12 = abs(x_9);
    float h_7 = floor(u_12 * 2.32830643653869629e-10f);
    uint l_3 = uint(u_12 - h_7 * 4.294967296e+09f);
    uint g_0 = uint(h_7);
    uint l_4;
    uint g_1;
    if(x_9 < 0.0f)
    {
        uint l_5 = ~l_3 + 1U;
        uint _S1600 = ~g_0;
        if(l_5 == 0U)
        {
            l_4 = 1U;
        }
        else
        {
            l_4 = 0U;
        }
        uint _S1601 = _S1600 + l_4;
        l_4 = l_5;
        g_1 = _S1601;
    }
    else
    {
        l_4 = l_3;
        g_1 = g_0;
    }
    uint sum_4 = *lo_7 + l_4;
    if(sum_4 < (*lo_7))
    {
        l_4 = 1U;
    }
    else
    {
        l_4 = 0U;
    }
    *hi_7 = *hi_7 + (g_1 + l_4);
    *lo_7 = sum_4;
    return;
}

float gi_value_0(uint lo_8, uint hi_8)
{
    bool negative_0 = (hi_8 & 2147483648U) != 0U;
    uint _S1602;
    uint _S1603;
    if(negative_0)
    {
        uint _S1604 = ~lo_8 + 1U;
        uint _S1605 = ~hi_8;
        if(_S1604 == 0U)
        {
            _S1602 = 1U;
        }
        else
        {
            _S1602 = 0U;
        }
        _S1602 = _S1605 + _S1602;
        _S1603 = _S1604;
    }
    else
    {
        _S1602 = hi_8;
        _S1603 = lo_8;
    }
    float v_18 = (float(_S1602) * 4.294967296e+09f + float(_S1603)) / 1.073741824e+09f;
    float _S1606;
    if(negative_0)
    {
        _S1606 = - v_18;
    }
    else
    {
        _S1606 = v_18;
    }
    return _S1606;
}

float gi_dlf_0(float r_30)
{
    if(!(r_30 > 0.0f))
    {
        return 0.0f;
    }
    if(r_30 > 33.0f)
    {
        return r_30 / (r_30 - 1.0f);
    }
    if((abs(r_30 - 1.0f)) < 0.00009999999747379f)
    {
        return 1.57079637050628662f;
    }
    float _S1607 = r_30 * r_30;
    float _S1608 = r_30 + 1.0f;
    uint _S1609 = uint(floor(0.5f * _S1608));
    float best_2 = abs(2.0f * r_30 * cos(1.57079637050628662f * r_30) / (1.0f - _S1607));
    uint l_6 = 1U;
    for(;;)
    {
        if(l_6 <= _S1609)
        {
        }
        else
        {
            break;
        }
        float a_10 = 6.28318548202514648f * float(l_6) / _S1608;
        float _S1610 = max(best_2, abs((sin(a_10) - sin(r_30 * a_10) / r_30) / (1.0f - 1.0f / _S1607)));
        uint _S1611 = l_6 + 1U;
        best_2 = _S1610;
        l_6 = _S1611;
    }
    return best_2;
}

float gi_factor_0(uint s_29, uint t_17, uint base_3, uint count_2, KernelContext_0 thread* kernelContext_224)
{
    bool _S1612;
    float x2_0 = 0.0f;
    float mm_0 = 0.0f;
    uint j_13 = t_17;
    for(;;)
    {
        if(j_13 < count_2)
        {
        }
        else
        {
            break;
        }
        uint _S1613 = w_cs_list_0(kernelContext_224);
        uint device* _S1614 = kernelContext_224->work_0+(_S1613 + base_3 + j_13);
        float3 u_13 = (float4(*(kernelContext_224->lp_0+st_x_0(*_S1614, 14U, 0U))) ).xyz;
        float _S1615 = max(x2_0, dot(u_13, u_13));
        float _S1616 = max(mm_0, (float4(*(kernelContext_224->chunks_0+4U * *_S1614)) ).w);
        uint j_14 = j_13 + 256U;
        x2_0 = _S1615;
        mm_0 = _S1616;
        j_13 = j_14;
    }
    (*kernelContext_224->g_gi_x_0)[t_17] = x2_0;
    (*kernelContext_224->g_gi_m_0)[t_17] = mm_0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint step_6 = 128U;
    for(;;)
    {
        if(step_6 > 0U)
        {
        }
        else
        {
            break;
        }
        if(t_17 < step_6)
        {
            uint _S1617 = t_17 + step_6;
            (*kernelContext_224->g_gi_x_0)[t_17] = max((*kernelContext_224->g_gi_x_0)[t_17], (*kernelContext_224->g_gi_x_0)[_S1617]);
            (*kernelContext_224->g_gi_m_0)[t_17] = max((*kernelContext_224->g_gi_m_0)[t_17], (*kernelContext_224->g_gi_m_0)[_S1617]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        step_6 = step_6 >> 1U;
    }
    float x2_1 = (*kernelContext_224->g_gi_x_0)[int(0)];
    float mm_1 = (*kernelContext_224->g_gi_m_0)[int(0)];
    float xn_0 = sqrt((*kernelContext_224->g_gi_x_0)[int(0)]);
    uint _S1618 = lp_body_0(s_29, kernelContext_224);
    float f0_0 = (float4(*(kernelContext_224->lp_0+(_S1618 + 2U))) ).w;
    bool any_1;
    if(x2_1 > 0.0f)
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
    thread array<uint, int(5)> lo_9;
    thread array<uint, int(5)> hi_9;
    uint i_26 = 0U;
    for(;;)
    {
        if(i_26 < 5U)
        {
        }
        else
        {
            break;
        }
        lo_9[i_26] = 0U;
        hi_9[i_26] = 0U;
        i_26 = i_26 + 1U;
    }
    uint j2_2 = t_17;
    for(;;)
    {
        if(any_1)
        {
            _S1612 = j2_2 < count_2;
        }
        else
        {
            _S1612 = false;
        }
        if(_S1612)
        {
        }
        else
        {
            break;
        }
        uint _S1619 = w_cs_list_0(kernelContext_224);
        uint device* _S1620 = kernelContext_224->work_0+(_S1619 + base_3 + j2_2);
        uint _S1621 = st_x_0(*_S1620, 14U, 0U);
        float3 u_14 = (float4(*(kernelContext_224->lp_0+_S1621)) ).xyz;
        float3 th_0 = (float4(*(kernelContext_224->lp_0+(_S1621 + 1U))) ).xyz;
        uint _S1622 = st_f_0(*_S1620, 14U);
        uint _S1623 = 4U * *_S1620;
        float4 _S1624 = float4(*(kernelContext_224->chunks_0+_S1623)) ;
        float4 _S1625 = float4(*(kernelContext_224->chunks_0+(_S1623 + 1U))) ;
        float4 _S1626 = float4(*(kernelContext_224->chunks_0+(_S1623 + 2U))) ;
        float _S1627 = th_0.x;
        float _S1628 = _S1625.w;
        float _S1629 = th_0.y;
        float _S1630 = _S1626.x;
        float _S1631 = th_0.z;
        float _S1632 = _S1626.y;
        float3 ith_0 = float3(_S1625.x * _S1627 + _S1628 * _S1629 + _S1630 * _S1631, _S1628 * _S1627 + _S1625.y * _S1629 + _S1632 * _S1631, _S1630 * _S1627 + _S1632 * _S1629 + _S1625.z * _S1631);
        gi_acc_0(&lo_9[int(0)], &hi_9[int(0)], (dot((float4(*(kernelContext_224->lp_0+_S1622)) ).xyz, u_14) + dot((float4(*(kernelContext_224->lp_0+(_S1622 + 1U))) ).xyz, th_0)) / (f0_0 * xn_0));
        float _S1633 = _S1624.w;
        gi_acc_0(&lo_9[int(1)], &hi_9[int(1)], (_S1633 * dot(u_14, u_14) + dot(th_0, ith_0)) / (mm_1 * x2_1));
        float3 p_23 = u_14 * float3((_S1633 / (mm_1 * xn_0))) ;
        gi_acc_0(&lo_9[int(2)], &hi_9[int(2)], p_23.x);
        gi_acc_0(&lo_9[int(3)], &hi_9[int(3)], p_23.y);
        gi_acc_0(&lo_9[int(4)], &hi_9[int(4)], p_23.z);
        j2_2 = j2_2 + 256U;
    }
    uint i2_2 = 0U;
    for(;;)
    {
        if(i2_2 < 5U)
        {
        }
        else
        {
            break;
        }
        uint _S1634 = 5U * t_17 + i2_2;
        (*kernelContext_224->g_gi_lo_0)[_S1634] = lo_9[i2_2];
        (*kernelContext_224->g_gi_hi_0)[_S1634] = hi_9[i2_2];
        i2_2 = i2_2 + 1U;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint step2_0 = 128U;
    for(;;)
    {
        if(step2_0 > 0U)
        {
        }
        else
        {
            break;
        }
        if(t_17 < step2_0)
        {
            uint i3_1 = 0U;
            for(;;)
            {
                if(i3_1 < 5U)
                {
                }
                else
                {
                    break;
                }
                uint a_11 = 5U * t_17 + i3_1;
                uint o_10 = 5U * (t_17 + step2_0) + i3_1;
                uint sum_5 = (*kernelContext_224->g_gi_lo_0)[a_11] + (*kernelContext_224->g_gi_lo_0)[o_10];
                uint _S1635 = (*kernelContext_224->g_gi_hi_0)[o_10];
                if(sum_5 < (*kernelContext_224->g_gi_lo_0)[a_11])
                {
                    j_13 = 1U;
                }
                else
                {
                    j_13 = 0U;
                }
                (*kernelContext_224->g_gi_hi_0)[a_11] = (*kernelContext_224->g_gi_hi_0)[a_11] + (_S1635 + j_13);
                (*kernelContext_224->g_gi_lo_0)[a_11] = sum_5;
                i3_1 = i3_1 + 1U;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        step2_0 = step2_0 >> 1U;
    }
    float work_sum_0 = gi_value_0((*kernelContext_224->g_gi_lo_0)[int(0)], (*kernelContext_224->g_gi_hi_0)[int(0)]);
    float inertia_0 = gi_value_0((*kernelContext_224->g_gi_lo_0)[int(1)], (*kernelContext_224->g_gi_hi_0)[int(1)]);
    float3 p_sum_0 = float3(gi_value_0((*kernelContext_224->g_gi_lo_0)[int(2)], (*kernelContext_224->g_gi_hi_0)[int(2)]), gi_value_0((*kernelContext_224->g_gi_lo_0)[int(3)], (*kernelContext_224->g_gi_hi_0)[int(3)]), gi_value_0((*kernelContext_224->g_gi_lo_0)[int(4)], (*kernelContext_224->g_gi_hi_0)[int(4)]));
    float inv_mass_8 = (float4(*(kernelContext_224->bodies_0+7U * s_29)) ).w;
    uint _S1636 = a_cs_0(s_29, kernelContext_224);
    uint _S1637 = atomic_load_explicit(kernelContext_224->atom_0+(_S1636 + 4U), memory_order_relaxed);
    if(_S1637 == 0U)
    {
        _S1612 = inv_mass_8 > 0.0f;
    }
    else
    {
        _S1612 = false;
    }
    float inertia_1;
    if(_S1612)
    {
        inertia_1 = inertia_0 - mm_1 * inv_mass_8 * dot(p_sum_0, p_sum_0);
    }
    else
    {
        inertia_1 = inertia_0;
    }
    float w_10 = f0_0 * xn_0 * work_sum_0;
    float m_6 = mm_1 * x2_1 * inertia_1;
    if(any_1)
    {
        any_1 = w_10 > 0.0f;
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
    float omega_0;
    if(any_1)
    {
        omega_0 = sqrt(w_10 / m_6);
    }
    else
    {
        omega_0 = 0.0f;
    }
    uint _S1638 = _S1618 + 6U;
    float tau_4 = (float4(*(kernelContext_224->lp_0+_S1638)) ).z;
    if(t_17 == 0U)
    {
        any_1 = count_2 > 0U;
    }
    else
    {
        any_1 = false;
    }
    if(any_1)
    {
        (*(kernelContext_224->lp_0+_S1638))[int(3)] = omega_0;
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

float gi_depth_0(uint k_63, float3 contact_20, float3 u_15, KernelContext_0 thread* kernelContext_225)
{
    float _S1639 = max(dot((float4(*(kernelContext_225->chunks_0+4U * k_63)) ).xyz - contact_20, u_15), 0.0f);
    uint at_24 = k_63;
    uint hop_0 = 0U;
    for(;;)
    {
        if(hop_0 < 64U)
        {
        }
        else
        {
            break;
        }
        uint _S1640 = 4U * at_24;
        float3 _S1641 = (float4(*(kernelContext_225->chunks_0+_S1640)) ).xyz;
        float4 _S1642 = float4(*(kernelContext_225->ext_0+(kernelContext_225->params_0->ext_chunks_0 + _S1640))) ;
        uint _S1643 = (as_type<uint>((_S1642.x)));
        uint _S1644 = (as_type<uint>((_S1642.y)));
        float best_3 = 0.0f;
        uint next_2 = 4294967295U;
        uint e_9 = 0U;
        for(;;)
        {
            if(e_9 < _S1644)
            {
            }
            else
            {
                break;
            }
            uint _S1645 = adj_bond_0(_S1643 + e_9, kernelContext_225);
            uint _S1646 = w_alive_0(kernelContext_225);
            if((*(kernelContext_225->work_0+(_S1646 + _S1645))) == 0U)
            {
                e_9 = e_9 + 1U;
                continue;
            }
            uint4 _S1647 = uint4(*(kernelContext_225->bonds_0+_S1645)) ;
            uint _S1648 = _S1647.x;
            uint o_11;
            if(_S1648 == at_24)
            {
                o_11 = _S1647.y;
            }
            else
            {
                o_11 = _S1648;
            }
            float3 d_29 = (float4(*(kernelContext_225->chunks_0+4U * o_11)) ).xyz - _S1641;
            float along_2 = dot(d_29, u_15);
            bool _S1649;
            if(along_2 > 0.0f)
            {
                _S1649 = (along_2 * along_2) >= (0.25f * dot(d_29, d_29));
            }
            else
            {
                _S1649 = false;
            }
            bool _S1650;
            if(_S1649)
            {
                _S1650 = along_2 > best_3;
            }
            else
            {
                _S1650 = false;
            }
            uint next_3;
            float best_4;
            if(_S1650)
            {
                best_4 = along_2;
                next_3 = o_11;
            }
            else
            {
                best_4 = best_3;
                next_3 = next_2;
            }
            best_3 = best_4;
            next_2 = next_3;
            e_9 = e_9 + 1U;
        }
        if(next_2 == 4294967295U)
        {
            return dot((float4(*(kernelContext_225->chunks_0+_S1640)) ).xyz - contact_20, u_15) + _S1639;
        }
        uint _S1651 = hop_0 + 1U;
        at_24 = next_2;
        hop_0 = _S1651;
    }
    uint _S1652 = a_counters_1(kernelContext_225);
    uint _S1653 = atomic_fetch_or_explicit(kernelContext_225->atom_0+(_S1652 + 3U), 512U, memory_order_relaxed);
    return 0.0f;
}

bool gp_in_cylinder_0(float3 p_24, float3 contact_21, float3 axis_2, float depth_3, float radius_1)
{
    float3 d_30 = p_24 - contact_21;
    float along_3 = dot(d_30, axis_2);
    bool _S1654;
    if(along_3 >= -9.99999997475242708e-07f)
    {
        _S1654 = along_3 <= (depth_3 + 9.99999997475242708e-07f);
    }
    else
    {
        _S1654 = false;
    }
    if(_S1654)
    {
        _S1654 = (length(d_30 - axis_2 * float3(along_3) )) <= (radius_1 + 9.99999997475242708e-07f);
    }
    else
    {
        _S1654 = false;
    }
    return _S1654;
}

bool gi_energy_breaks_0(const JointMaterial_0 thread* mat_2, const JointBond_0 thread* law_1, float4 idx_1, float3 q_lin_7, float3 q_ang_7)
{
    float4 _S1655 = law_1->stiff0_0;
    float kn_0 = law_1->stiff0_0.x;
    float ks_0 = law_1->stiff0_0.y;
    float psi_c_0;
    if(ks_0 > 0.0f)
    {
        float _S1656 = q_lin_7.x;
        float _S1657 = q_lin_7.y;
        psi_c_0 = (_S1656 * _S1656 + _S1657 * _S1657) / ks_0;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    float _S1658 = _S1655.z;
    float l_ts_0;
    if(_S1658 > 0.0f)
    {
        float _S1659 = q_ang_7.x;
        l_ts_0 = _S1659 * _S1659 / _S1658;
    }
    else
    {
        l_ts_0 = 0.0f;
    }
    float _S1660 = psi_c_0 + l_ts_0;
    float _S1661 = _S1655.w;
    if(_S1661 > 0.0f)
    {
        float _S1662 = q_ang_7.y;
        psi_c_0 = _S1662 * _S1662 / _S1661;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    float _S1663 = _S1660 + psi_c_0;
    float _S1664 = law_1->stiff1_0.x;
    if(_S1664 > 0.0f)
    {
        float _S1665 = q_ang_7.z;
        psi_c_0 = _S1665 * _S1665 / _S1664;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    float _S1666 = _S1663 + psi_c_0;
    float _S1667 = q_lin_7.z;
    bool _S1668;
    if(_S1667 > 0.0f)
    {
        _S1668 = kn_0 > 0.0f;
    }
    else
    {
        _S1668 = false;
    }
    if(_S1668)
    {
        psi_c_0 = _S1667 * _S1667 / kn_0;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    float psi_ts_0 = 0.5f * (_S1666 + psi_c_0);
    if(_S1667 < 0.0f)
    {
        _S1668 = kn_0 > 0.0f;
    }
    else
    {
        _S1668 = false;
    }
    if(_S1668)
    {
        psi_c_0 = 0.5f * _S1667 * _S1667 / kn_0;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    float _S1669 = idx_1.x;
    float _S1670 = idx_1.y;
    bool tension_1 = _S1669 >= _S1670;
    if(tension_1)
    {
        l_ts_0 = _S1669;
    }
    else
    {
        l_ts_0 = _S1670;
    }
    float g_ts_0;
    if(tension_1)
    {
        g_ts_0 = mat_2->energy_0.y;
    }
    else
    {
        g_ts_0 = mat_2->energy_0.z;
    }
    float _S1671 = max(idx_1.z, idx_1.w);
    float a_12 = law_1->geom0_0.x;
    if(l_ts_0 > 1.0f)
    {
        _S1668 = psi_ts_0 >= (g_ts_0 * a_12 * l_ts_0);
    }
    else
    {
        _S1668 = false;
    }
    if(_S1668)
    {
        _S1668 = true;
    }
    else
    {
        if(_S1671 > 1.0f)
        {
            _S1668 = psi_c_0 > 0.0f;
        }
        else
        {
            _S1668 = false;
        }
        if(_S1668)
        {
            _S1668 = psi_c_0 >= (mat_2->energy_0.w * a_12 * _S1671);
        }
        else
        {
            _S1668 = false;
        }
    }
    return _S1668;
}

float gp_fracture_energy_0(const JointMaterial_0 thread* mat_3, const JointBond_0 thread* law_2, float4 idx_2, float3 q_lin_8, float3 q_ang_8, bool energy_rule_0)
{
    float _S1672 = idx_2.x;
    float _S1673 = idx_2.y;
    bool tension_2 = _S1672 >= _S1673;
    float l_ts_1;
    if(tension_2)
    {
        l_ts_1 = _S1672;
    }
    else
    {
        l_ts_1 = _S1673;
    }
    float g_ts_1;
    if(tension_2)
    {
        g_ts_1 = mat_3->energy_0.y;
    }
    else
    {
        g_ts_1 = mat_3->energy_0.z;
    }
    float _S1674 = max(idx_2.z, idx_2.w);
    float a_13 = law_2->geom0_0.x;
    bool _S1675 = _S1674 > l_ts_1;
    bool crushing_0;
    if(energy_rule_0)
    {
        float4 _S1676 = law_2->stiff0_0;
        float kn_1 = law_2->stiff0_0.x;
        float ks_1 = law_2->stiff0_0.y;
        float psi_c_1;
        if(ks_1 > 0.0f)
        {
            float _S1677 = q_lin_8.x;
            float _S1678 = q_lin_8.y;
            psi_c_1 = (_S1677 * _S1677 + _S1678 * _S1678) / ks_1;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        float _S1679 = _S1676.z;
        float r_ts_0;
        if(_S1679 > 0.0f)
        {
            float _S1680 = q_ang_8.x;
            r_ts_0 = _S1680 * _S1680 / _S1679;
        }
        else
        {
            r_ts_0 = 0.0f;
        }
        float _S1681 = psi_c_1 + r_ts_0;
        float _S1682 = _S1676.w;
        if(_S1682 > 0.0f)
        {
            float _S1683 = q_ang_8.y;
            psi_c_1 = _S1683 * _S1683 / _S1682;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        float _S1684 = _S1681 + psi_c_1;
        float _S1685 = law_2->stiff1_0.x;
        if(_S1685 > 0.0f)
        {
            float _S1686 = q_ang_8.z;
            psi_c_1 = _S1686 * _S1686 / _S1685;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        float _S1687 = _S1684 + psi_c_1;
        float _S1688 = q_lin_8.z;
        if(_S1688 > 0.0f)
        {
            crushing_0 = kn_1 > 0.0f;
        }
        else
        {
            crushing_0 = false;
        }
        if(crushing_0)
        {
            psi_c_1 = _S1688 * _S1688 / kn_1;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        float psi_ts_1 = 0.5f * (_S1687 + psi_c_1);
        if(_S1688 < 0.0f)
        {
            crushing_0 = kn_1 > 0.0f;
        }
        else
        {
            crushing_0 = false;
        }
        if(crushing_0)
        {
            psi_c_1 = 0.5f * _S1688 * _S1688 / kn_1;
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
            r_ts_0 = psi_ts_1 / (g_ts_1 * a_13 * l_ts_1);
        }
        else
        {
            r_ts_0 = 0.0f;
        }
        if(_S1674 > 1.0f)
        {
            crushing_0 = (mat_3->energy_0.w) > 0.0f;
        }
        else
        {
            crushing_0 = false;
        }
        float r_c_0;
        if(crushing_0)
        {
            r_c_0 = psi_c_1 / (mat_3->energy_0.w * a_13 * _S1674);
        }
        else
        {
            r_c_0 = 0.0f;
        }
        crushing_0 = r_c_0 > r_ts_0;
    }
    else
    {
        crushing_0 = _S1675;
    }
    if(crushing_0)
    {
        l_ts_1 = mat_3->energy_0.w;
    }
    else
    {
        l_ts_1 = g_ts_1;
    }
    return l_ts_1 * a_13;
}

void gp_verdict_break_0(uint i_27, uint s_30, float scale_5, float3 contact_22, float3 axis_3, float depth_4, float radius_2, float local_1, KernelContext_0 thread* kernelContext_226)
{
    uint4 _S1689 = uint4(*(kernelContext_226->bonds_0+i_27)) ;
    LpBond_0 _S1690 = lp_bond_0(i_27, kernelContext_226);
    float r_31 = length(_S1690.centroid_0 - contact_22);
    if(r_31 <= local_1)
    {
        return;
    }
    bool near_0;
    if(r_31 <= depth_4)
    {
        near_0 = true;
    }
    else
    {
        near_0 = gp_in_cylinder_0(_S1690.centroid_0, contact_22, axis_3, depth_4, radius_2);
    }
    float f_14;
    if(near_0)
    {
        f_14 = kernelContext_226->params_0->gi_scale_0;
    }
    else
    {
        f_14 = scale_5;
    }
    uint _S1691 = _S1689.x;
    uint _S1692 = _S1689.y;
    thread LpBond_0 _S1693 = _S1690;
    thread float3 q_lin_9;
    thread float3 q_ang_9;
    st_force_0(&_S1693, _S1691, _S1692, 14U, 0U, &q_lin_9, &q_ang_9, kernelContext_226);
    q_lin_9 = q_lin_9 * float3(f_14) ;
    q_ang_9 = q_ang_9 * float3(f_14) ;
    if((kernelContext_226->params_0->load_model_0) == 1U)
    {
        thread LpBond_0 _S1694 = _S1690;
        thread float3 b_lin_1;
        thread float3 b_ang_1;
        lp_force_0(&_S1694, _S1691, _S1692, 0U, &b_lin_1, &b_ang_1, kernelContext_226);
        q_lin_9 = q_lin_9 + b_lin_1;
        q_ang_9 = q_ang_9 + b_ang_1;
    }
    thread JointBond_0 _S1695 = _S1690.law_0;
    Measures_0 _S1696 = stress_measures_0(&_S1695, q_lin_9, q_ang_9);
    JointMaterial_0 _S1697 = lp_material_0(_S1690.law_0.ids_3.x, kernelContext_226);
    float _S1698 = _S1690.law_0.geom1_0.w;
    thread JointMaterial_0 _S1699 = _S1697;
    thread JointBond_0 _S1700 = _S1690.law_0;
    thread Measures_0 _S1701 = _S1696;
    float4 _S1702 = failure_indices_0(&_S1699, &_S1700, &_S1701, _S1698);
    bool broken_0;
    if(near_0)
    {
        broken_0 = (max(max(_S1702.x, _S1702.y), max(_S1702.z, _S1702.w))) >= 1.0f;
    }
    else
    {
        thread JointMaterial_0 _S1703 = _S1697;
        thread JointBond_0 _S1704 = _S1690.law_0;
        bool _S1705 = gi_energy_breaks_0(&_S1703, &_S1704, _S1702, q_lin_9, q_ang_9);
        broken_0 = _S1705;
    }
    if(broken_0)
    {
        uint _S1706 = w_alive_0(kernelContext_226);
        *(kernelContext_226->work_0+(_S1706 + i_27)) = 0U;
        uint _S1707 = a_dirty_0(kernelContext_226);
        uint _S1708 = atomic_fetch_or_explicit(kernelContext_226->atom_0+(_S1707 + s_30), 1U, memory_order_relaxed);
        uint _S1709 = a_counters_1(kernelContext_226);
        uint _S1710 = atomic_fetch_add_explicit(kernelContext_226->atom_0+_S1709, 1U, memory_order_relaxed);
        uint _S1711 = atomic_fetch_add_explicit(kernelContext_226->atom_0+(_S1709 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_27, kernelContext_226);
        uint _S1712 = atomic_fetch_add_explicit(kernelContext_226->atom_0+(_S1709 + 17U), 1U, memory_order_relaxed);
        if((kernelContext_226->params_0->gi_mode_0) == 7U)
        {
            broken_0 = radius_2 >= 0.0f;
        }
        else
        {
            broken_0 = false;
        }
        if(broken_0)
        {
            uint _S1713 = a_il_0(s_30, kernelContext_226);
            uint _S1714 = _S1713 + 4U;
            bool _S1715 = !near_0;
            thread JointMaterial_0 _S1716 = _S1697;
            thread JointBond_0 _S1717 = _S1690.law_0;
            float _S1718 = gp_fracture_energy_0(&_S1716, &_S1717, _S1702, q_lin_9, q_ang_9, _S1715);
            add64_0(_S1714, _S1718, 1024.0f, kernelContext_226);
        }
    }
    return;
}

void gp_verdict_0(uint s_31, uint t_18, uint base_4, uint count_3, KernelContext_0 thread* kernelContext_227)
{
    float _S1719 = kernelContext_227->params_0->gi_scale_0;
    float _S1720 = gi_factor_0(s_31, t_18, base_4, count_3, kernelContext_227);
    float _S1721 = _S1719 * _S1720;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint _S1722 = 7U * s_31;
    thread Quat_0 sq_0;
    thread float3 s_origin_0;
    structure_pose_0(s_31, _S1722, &sq_0, &s_origin_0, kernelContext_227);
    uint _S1723 = lp_body_0(s_31, kernelContext_227);
    float4 _S1724 = float4(*(kernelContext_227->lp_0+(_S1723 + 2U))) ;
    float4 _S1725 = float4(*(kernelContext_227->lp_0+(_S1723 + 3U))) ;
    float4 _S1726 = float4(*(kernelContext_227->lp_0+(_S1723 + 4U))) ;
    float4 _S1727 = float4(*(kernelContext_227->lp_0+(_S1723 + 5U))) ;
    thread Quat_0 _S1728 = sq_0;
    Quat_0 _S1729 = conj_0(&_S1728);
    float3 _S1730 = _S1724.xyz;
    float3 _S1731 = _S1730 - s_origin_0;
    thread Quat_0 _S1732 = _S1729;
    float3 _S1733 = rotate_0(&_S1732, _S1731);
    thread Quat_0 _S1734 = sq_0;
    Quat_0 _S1735 = conj_0(&_S1734);
    float3 _S1736 = _S1725.xyz;
    thread Quat_0 _S1737 = _S1735;
    float3 _S1738 = rotate_0(&_S1737, _S1736);
    uint _S1739 = a_cs_0(s_31, kernelContext_227);
    uint _S1740 = atomic_load_explicit(kernelContext_227->atom_0+(_S1739 + 1U), memory_order_relaxed);
    uint entry_4 = _S1740 - 1U;
    uint _S1741 = atomic_load_explicit(kernelContext_227->atom_0+(_S1739 + 11U), memory_order_relaxed);
    bool instep_0 = _S1741 != 0U;
    float local_2;
    if(instep_0)
    {
        local_2 = 0.0f;
    }
    else
    {
        local_2 = _S1726.x;
    }
    bool _S1742;
    if(instep_0)
    {
        _S1742 = count_3 > 0U;
    }
    else
    {
        _S1742 = false;
    }
    float depth_5;
    if(_S1742)
    {
        float _S1743 = gi_depth_0(entry_4, _S1733, _S1738, kernelContext_227);
        depth_5 = _S1743;
    }
    else
    {
        depth_5 = local_2;
    }
    float _S1744 = max(_S1726.y, 0.00100000004749745f);
    float _S1745 = max(_S1725.w, 0.00100000004749745f);
    float radius_3;
    if(instep_0)
    {
        radius_3 = depth_5 + sqrt(_S1744 * pow(15.0f * _S1726.x * _S1745 * _S1745 / (16.0f * (1.0f / (1.0f / max(_S1726.z, 1.0f) + 1.0f / (float4(*(kernelContext_227->geometry_0+(3U * entry_4 + 1U))) ).w)) * sqrt(_S1744)), 0.40000000596046448f));
    }
    else
    {
        radius_3 = -1.0f;
    }
    if((kernelContext_227->params_0->gi_mode_0) == 7U)
    {
        _S1742 = instep_0;
    }
    else
    {
        _S1742 = false;
    }
    uint j_15;
    if(_S1742)
    {
        j_15 = 1U;
    }
    else
    {
        j_15 = 0U;
    }
    bool plug_2 = (group_uniform_0(j_15, t_18)) != 0U;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    j_15 = t_18;
    for(;;)
    {
        if(j_15 < count_3)
        {
        }
        else
        {
            break;
        }
        uint _S1746 = w_cs_list_0(kernelContext_227);
        uint k_64 = *(kernelContext_227->work_0+(_S1746 + base_4 + j_15));
        uint e_10;
        if(plug_2)
        {
            uint _S1747 = s_31 + 1U;
            if(gp_in_cylinder_0((float4(*(kernelContext_227->chunks_0+4U * k_64)) ).xyz, _S1733, _S1738, depth_5, radius_3))
            {
                e_10 = 0U;
            }
            else
            {
                e_10 = 2147483648U;
            }
            uint mark_5 = _S1747 | e_10;
            if(k_64 == entry_4)
            {
                _S1742 = true;
            }
            else
            {
                bool _S1748 = il_crossed_0(k_64, _S1730 - _S1736 * float3(_S1744) , _S1736, depth_5 + 2.0f * _S1744, _S1744, kernelContext_227);
                _S1742 = _S1748;
            }
            uint mark_6;
            if(_S1742)
            {
                mark_6 = mark_5 | 1073741824U;
            }
            else
            {
                mark_6 = mark_5;
            }
            uint _S1749 = w_carry_0(kernelContext_227);
            *(kernelContext_227->work_0+(_S1749 + k_64)) = mark_6;
        }
        float4 _S1750 = float4(*(kernelContext_227->ext_0+(kernelContext_227->params_0->ext_chunks_0 + 4U * k_64))) ;
        uint _S1751 = (as_type<uint>((_S1750.x)));
        uint _S1752 = (as_type<uint>((_S1750.y)));
        e_10 = 0U;
        for(;;)
        {
            if(e_10 < _S1752)
            {
            }
            else
            {
                break;
            }
            uint _S1753 = adj_bond_0(_S1751 + e_10, kernelContext_227);
            if(((uint4(*(kernelContext_227->bonds_0+_S1753)) ).x) == k_64)
            {
                uint _S1754 = w_alive_0(kernelContext_227);
                _S1742 = (*(kernelContext_227->work_0+(_S1754 + _S1753))) != 0U;
            }
            else
            {
                _S1742 = false;
            }
            if(_S1742)
            {
                gp_verdict_break_0(_S1753, s_31, _S1721, _S1733, _S1738, depth_5, radius_3, local_2, kernelContext_227);
            }
            e_10 = e_10 + 1U;
        }
        j_15 = j_15 + 256U;
    }
    if(!plug_2)
    {
        return;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if(t_18 == 0U)
    {
        uint _S1755 = a_dirty_0(kernelContext_227);
        uint _S1756 = atomic_load_explicit(kernelContext_227->atom_0+(_S1755 + s_31), memory_order_relaxed);
        _S1742 = _S1756 != 0U;
    }
    else
    {
        _S1742 = false;
    }
    if(_S1742)
    {
        uint _S1757 = a_il_0(s_31, kernelContext_227);
        float _S1758 = read64_0(_S1757 + 4U, 1024.0f, kernelContext_227);
        float m_s_1 = _S1727.z;
        il_impulse_0(s_31, (as_type<uint>((_S1726.w))), m_s_1, _S1730, _S1736, m_s_1 * (_S1745 - sqrt(max(_S1745 * _S1745 - 2.0f * _S1758 / m_s_1, 0.0f))), kernelContext_227);
        *(kernelContext_227->lp_0+_S1723) = packed_float4(float4((float4(*(kernelContext_227->bodies_0+(_S1722 + 3U))) ).xyz, 0.0f)) ;
    }
    return;
}

void gi_verdict_break_0(uint i_28, uint s_32, float scale_6, float3 contact_23, float depth_6, float local_3, KernelContext_0 thread* kernelContext_228)
{
    uint4 _S1759 = uint4(*(kernelContext_228->bonds_0+i_28)) ;
    LpBond_0 _S1760 = lp_bond_0(i_28, kernelContext_228);
    float r_32 = length(_S1760.centroid_0 - contact_23);
    if(r_32 <= local_3)
    {
        return;
    }
    bool near_1 = r_32 <= depth_6;
    bool energy_1;
    if((kernelContext_228->params_0->gi_mode_0) == 5U)
    {
        energy_1 = true;
    }
    else
    {
        energy_1 = near_1;
    }
    float f_15;
    if(energy_1)
    {
        f_15 = kernelContext_228->params_0->gi_scale_0;
    }
    else
    {
        f_15 = scale_6;
    }
    uint _S1761 = _S1759.x;
    uint _S1762 = _S1759.y;
    thread LpBond_0 _S1763 = _S1760;
    thread float3 q_lin_10;
    thread float3 q_ang_10;
    st_force_0(&_S1763, _S1761, _S1762, 14U, 0U, &q_lin_10, &q_ang_10, kernelContext_228);
    q_lin_10 = q_lin_10 * float3(f_15) ;
    q_ang_10 = q_ang_10 * float3(f_15) ;
    if((kernelContext_228->params_0->load_model_0) == 1U)
    {
        thread LpBond_0 _S1764 = _S1760;
        thread float3 b_lin_2;
        thread float3 b_ang_2;
        lp_force_0(&_S1764, _S1761, _S1762, 0U, &b_lin_2, &b_ang_2, kernelContext_228);
        q_lin_10 = q_lin_10 + b_lin_2;
        q_ang_10 = q_ang_10 + b_ang_2;
    }
    thread JointBond_0 _S1765 = _S1760.law_0;
    Measures_0 _S1766 = stress_measures_0(&_S1765, q_lin_10, q_ang_10);
    JointMaterial_0 _S1767 = lp_material_0(_S1760.law_0.ids_3.x, kernelContext_228);
    float _S1768 = _S1760.law_0.geom1_0.w;
    thread JointMaterial_0 _S1769 = _S1767;
    thread JointBond_0 _S1770 = _S1760.law_0;
    thread Measures_0 _S1771 = _S1766;
    float4 _S1772 = failure_indices_0(&_S1769, &_S1770, &_S1771, _S1768);
    if((kernelContext_228->params_0->gi_mode_0) == 5U)
    {
        energy_1 = true;
    }
    else
    {
        if((kernelContext_228->params_0->gi_mode_0) == 4U)
        {
            energy_1 = !near_1;
        }
        else
        {
            energy_1 = false;
        }
    }
    bool broken_1;
    if(energy_1)
    {
        thread JointMaterial_0 _S1773 = _S1767;
        thread JointBond_0 _S1774 = _S1760.law_0;
        bool _S1775 = gi_energy_breaks_0(&_S1773, &_S1774, _S1772, q_lin_10, q_ang_10);
        broken_1 = _S1775;
    }
    else
    {
        broken_1 = (max(max(_S1772.x, _S1772.y), max(_S1772.z, _S1772.w))) >= 1.0f;
    }
    if(broken_1)
    {
        uint _S1776 = w_alive_0(kernelContext_228);
        *(kernelContext_228->work_0+(_S1776 + i_28)) = 0U;
        uint _S1777 = a_dirty_0(kernelContext_228);
        uint _S1778 = atomic_fetch_or_explicit(kernelContext_228->atom_0+(_S1777 + s_32), 1U, memory_order_relaxed);
        uint _S1779 = a_counters_1(kernelContext_228);
        uint _S1780 = atomic_fetch_add_explicit(kernelContext_228->atom_0+_S1779, 1U, memory_order_relaxed);
        uint _S1781 = atomic_fetch_add_explicit(kernelContext_228->atom_0+(_S1779 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_28, kernelContext_228);
        uint _S1782 = atomic_fetch_add_explicit(kernelContext_228->atom_0+(_S1779 + 17U), 1U, memory_order_relaxed);
    }
    return;
}

void gi_verdict_0(uint s_33, uint t_19, uint base_5, uint count_4, KernelContext_0 thread* kernelContext_229)
{
    if((kernelContext_229->params_0->gi_mode_0) >= 6U)
    {
        gp_verdict_0(s_33, t_19, base_5, count_4, kernelContext_229);
        return;
    }
    float scale_7 = kernelContext_229->params_0->gi_scale_0;
    float scale_8;
    if((kernelContext_229->params_0->gi_mode_0) != 5U)
    {
        float _S1783 = gi_factor_0(s_33, t_19, base_5, count_4, kernelContext_229);
        float scale_9 = scale_7 * _S1783;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        scale_8 = scale_9;
    }
    else
    {
        scale_8 = scale_7;
    }
    uint _S1784 = a_cs_0(s_33, kernelContext_229);
    uint _S1785 = atomic_load_explicit(kernelContext_229->atom_0+(_S1784 + 11U), memory_order_relaxed);
    bool predicted_0 = _S1785 == 0U;
    float local_4;
    if(predicted_0)
    {
        uint _S1786 = lp_body_0(s_33, kernelContext_229);
        local_4 = (float4(*(kernelContext_229->lp_0+(_S1786 + 4U))) ).x;
    }
    else
    {
        local_4 = 0.0f;
    }
    thread Quat_0 sq_1;
    thread float3 s_origin_1;
    structure_pose_0(s_33, 7U * s_33, &sq_1, &s_origin_1, kernelContext_229);
    thread Quat_0 _S1787 = sq_1;
    Quat_0 _S1788 = conj_0(&_S1787);
    uint _S1789 = lp_body_0(s_33, kernelContext_229);
    float3 _S1790 = (float4(*(kernelContext_229->lp_0+(_S1789 + 2U))) ).xyz - s_origin_1;
    thread Quat_0 _S1791 = _S1788;
    float3 _S1792 = rotate_0(&_S1791, _S1790);
    bool _S1793;
    if(!predicted_0)
    {
        _S1793 = count_4 > 0U;
    }
    else
    {
        _S1793 = false;
    }
    float depth_7;
    if(_S1793)
    {
        thread Quat_0 _S1794 = sq_1;
        Quat_0 _S1795 = conj_0(&_S1794);
        float3 _S1796 = (float4(*(kernelContext_229->lp_0+(_S1789 + 3U))) ).xyz;
        thread Quat_0 _S1797 = _S1795;
        float3 _S1798 = rotate_0(&_S1797, _S1796);
        uint _S1799 = atomic_load_explicit(kernelContext_229->atom_0+(_S1784 + 1U), memory_order_relaxed);
        float _S1800 = gi_depth_0(_S1799 - 1U, _S1792, _S1798, kernelContext_229);
        depth_7 = _S1800;
    }
    else
    {
        depth_7 = local_4;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint j_16 = t_19;
    for(;;)
    {
        if(j_16 < count_4)
        {
        }
        else
        {
            break;
        }
        uint _S1801 = w_cs_list_0(kernelContext_229);
        uint device* _S1802 = kernelContext_229->work_0+(_S1801 + base_5 + j_16);
        uint k_65 = *_S1802;
        float4 _S1803 = float4(*(kernelContext_229->ext_0+(kernelContext_229->params_0->ext_chunks_0 + 4U * *_S1802))) ;
        uint _S1804 = (as_type<uint>((_S1803.x)));
        uint _S1805 = (as_type<uint>((_S1803.y)));
        uint e_11 = 0U;
        for(;;)
        {
            if(e_11 < _S1805)
            {
            }
            else
            {
                break;
            }
            uint _S1806 = adj_bond_0(_S1804 + e_11, kernelContext_229);
            if(((uint4(*(kernelContext_229->bonds_0+_S1806)) ).x) == k_65)
            {
                uint _S1807 = w_alive_0(kernelContext_229);
                _S1793 = (*(kernelContext_229->work_0+(_S1807 + _S1806))) != 0U;
            }
            else
            {
                _S1793 = false;
            }
            if(_S1793)
            {
                gi_verdict_break_0(_S1806, s_33, scale_8, _S1792, depth_7, local_4, kernelContext_229);
            }
            e_11 = e_11 + 1U;
        }
        j_16 = j_16 + 256U;
    }
    return;
}

void gi_break_0(uint i_29, uint s_34, float scale_10, float3 contact_24, float local_5, KernelContext_0 thread* kernelContext_230)
{
    uint4 _S1808 = uint4(*(kernelContext_230->bonds_0+i_29)) ;
    LpBond_0 _S1809 = lp_bond_0(i_29, kernelContext_230);
    if((length(_S1809.centroid_0 - contact_24)) <= local_5)
    {
        return;
    }
    uint _S1810 = _S1808.x;
    uint _S1811 = _S1808.y;
    thread LpBond_0 _S1812 = _S1809;
    thread float3 q_lin_11;
    thread float3 q_ang_11;
    st_force_0(&_S1812, _S1810, _S1811, 14U, 0U, &q_lin_11, &q_ang_11, kernelContext_230);
    float3 _S1813 = float3(scale_10) ;
    q_lin_11 = q_lin_11 * _S1813;
    q_ang_11 = q_ang_11 * _S1813;
    if((kernelContext_230->params_0->load_model_0) == 1U)
    {
        thread LpBond_0 _S1814 = _S1809;
        thread float3 b_lin_3;
        thread float3 b_ang_3;
        lp_force_0(&_S1814, _S1810, _S1811, 0U, &b_lin_3, &b_ang_3, kernelContext_230);
        q_lin_11 = q_lin_11 + b_lin_3;
        q_ang_11 = q_ang_11 + b_ang_3;
    }
    thread JointBond_0 _S1815 = _S1809.law_0;
    Measures_0 _S1816 = stress_measures_0(&_S1815, q_lin_11, q_ang_11);
    JointMaterial_0 _S1817 = lp_material_0(_S1809.law_0.ids_3.x, kernelContext_230);
    float _S1818 = _S1809.law_0.geom1_0.w;
    thread JointMaterial_0 _S1819 = _S1817;
    thread JointBond_0 _S1820 = _S1809.law_0;
    thread Measures_0 _S1821 = _S1816;
    float4 _S1822 = failure_indices_0(&_S1819, &_S1820, &_S1821, _S1818);
    if((max(max(_S1822.x, _S1822.y), max(_S1822.z, _S1822.w))) >= 1.0f)
    {
        uint _S1823 = w_alive_0(kernelContext_230);
        *(kernelContext_230->work_0+(_S1823 + i_29)) = 0U;
        uint _S1824 = a_dirty_0(kernelContext_230);
        uint _S1825 = atomic_fetch_or_explicit(kernelContext_230->atom_0+(_S1824 + s_34), 1U, memory_order_relaxed);
        uint _S1826 = a_counters_1(kernelContext_230);
        uint _S1827 = atomic_fetch_add_explicit(kernelContext_230->atom_0+_S1826, 1U, memory_order_relaxed);
        uint _S1828 = atomic_fetch_add_explicit(kernelContext_230->atom_0+(_S1826 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_29, kernelContext_230);
        uint _S1829 = atomic_fetch_add_explicit(kernelContext_230->atom_0+(_S1826 + 17U), 1U, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_gi_solve(uint3 group_4 [[threadgroup_position_in_grid]], uint3 thread_7 [[thread_position_in_threadgroup]], FractureParams_0 constant* params_89 [[buffer(0)]], atomic<uint> device* atom_89 [[buffer(5)]], uint device* work_89 [[buffer(4)]], uint device* sort_89 [[buffer(11)]], packed_float4 device* loads_89 [[buffer(12)]], packed_float4 device* frames_89 [[buffer(6)]], packed_float4 device* bodies_89 [[buffer(7)]], packed_float4 device* chunks_89 [[buffer(1)]], Record_natural_0 device* manifolds_89 [[buffer(10)]], packed_uint4 device* bonds_89 [[buffer(2)]], uint device* args_89 [[buffer(13)]], uint device* info_89 [[buffer(15)]], ScanParams_0 constant* scan_89 [[buffer(14)]], packed_float4 device* parts_89 [[buffer(3)]], packed_float4 device* colliders_89 [[buffer(8)]], packed_uint4 device* collider_info_89 [[buffer(9)]], packed_float4 device* view_chunks_89 [[buffer(17)]], ViewParams_0 constant* view_89 [[buffer(16)]], packed_float4 device* objects_89 [[buffer(18)]], uint device* shot_bodies_89 [[buffer(20)]], float device* lines_89 [[buffer(19)]], packed_float4 device* geometry_89 [[buffer(21)]], packed_float4 device* shots_89 [[buffer(22)]], packed_float4 device* lp_89 [[buffer(24)]], packed_float4 device* ext_92 [[buffer(23)]], packed_float4 device* engine_contacts_89 [[buffer(25)]], CrushParams_0 constant* crush_89 [[buffer(28)]], packed_float4 device* crush_rw_89 [[buffer(27)]], packed_float4 device* crush_tab_89 [[buffer(26)]])
{
    bool _S1830;
    uint j3_1;
    thread KernelContext_0 kernelContext_231;
    (&kernelContext_231)->params_0 = params_89;
    (&kernelContext_231)->atom_0 = atom_89;
    (&kernelContext_231)->work_0 = work_89;
    (&kernelContext_231)->sort_0 = sort_89;
    (&kernelContext_231)->loads_0 = loads_89;
    (&kernelContext_231)->frames_0 = frames_89;
    (&kernelContext_231)->bodies_0 = bodies_89;
    (&kernelContext_231)->chunks_0 = chunks_89;
    (&kernelContext_231)->manifolds_0 = manifolds_89;
    (&kernelContext_231)->bonds_0 = bonds_89;
    (&kernelContext_231)->args_0 = args_89;
    (&kernelContext_231)->info_0 = info_89;
    (&kernelContext_231)->scan_0 = scan_89;
    (&kernelContext_231)->parts_0 = parts_89;
    (&kernelContext_231)->colliders_0 = colliders_89;
    (&kernelContext_231)->collider_info_0 = collider_info_89;
    (&kernelContext_231)->view_chunks_0 = view_chunks_89;
    (&kernelContext_231)->view_0 = view_89;
    (&kernelContext_231)->objects_0 = objects_89;
    (&kernelContext_231)->shot_bodies_0 = shot_bodies_89;
    (&kernelContext_231)->lines_0 = lines_89;
    (&kernelContext_231)->geometry_0 = geometry_89;
    (&kernelContext_231)->shots_0 = shots_89;
    (&kernelContext_231)->lp_0 = lp_89;
    (&kernelContext_231)->ext_0 = ext_92;
    (&kernelContext_231)->engine_contacts_0 = engine_contacts_89;
    (&kernelContext_231)->crush_0 = crush_89;
    (&kernelContext_231)->crush_rw_0 = crush_rw_89;
    (&kernelContext_231)->crush_tab_0 = crush_tab_89;
    threadgroup array<uint, int(1024)> g_scan_89;
    (&kernelContext_231)->g_scan_0 = &g_scan_89;
    threadgroup array<float, int(64)> g_il_best_89;
    (&kernelContext_231)->g_il_best_0 = &g_il_best_89;
    threadgroup array<float, int(256)> g_gi_x_89;
    (&kernelContext_231)->g_gi_x_0 = &g_gi_x_89;
    threadgroup array<float, int(256)> g_gi_m_89;
    (&kernelContext_231)->g_gi_m_0 = &g_gi_m_89;
    threadgroup array<uint, int(1280)> g_gi_lo_89;
    (&kernelContext_231)->g_gi_lo_0 = &g_gi_lo_89;
    threadgroup array<uint, int(1280)> g_gi_hi_89;
    (&kernelContext_231)->g_gi_hi_0 = &g_gi_hi_89;
    uint t_20 = thread_7.x;
    uint _S1831 = group_4.x;
    uint _S1832 = a_counters_1(&kernelContext_231);
    uint _S1833 = atomic_load_explicit((&kernelContext_231)->atom_0+(_S1832 + 18U), memory_order_relaxed);
    uint j_17;
    if(_S1831 < _S1833)
    {
        j_17 = 1U;
    }
    else
    {
        j_17 = 0U;
    }
    if((group_uniform_0(j_17, t_20)) == 0U)
    {
        return;
    }
    uint _S1834 = w_cs_bodies_0(&kernelContext_231);
    uint device* _S1835 = (&kernelContext_231)->work_0+(_S1834 + _S1831);
    uint s_35 = *_S1835;
    uint _S1836 = a_cs_0(*_S1835, &kernelContext_231);
    uint base_6 = atomic_load_explicit((&kernelContext_231)->atom_0+(_S1836 + 6U), memory_order_relaxed);
    uint count_5 = atomic_load_explicit((&kernelContext_231)->atom_0+(_S1836 + 5U), memory_order_relaxed);
    j_17 = t_20;
    for(;;)
    {
        if(j_17 < count_5)
        {
        }
        else
        {
            break;
        }
        uint _S1837 = w_cs_list_0(&kernelContext_231);
        cs_load_0(*((&kernelContext_231)->work_0+(_S1837 + base_6 + j_17)), s_35, &kernelContext_231);
        j_17 = j_17 + 256U;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint j2_3 = t_20;
    for(;;)
    {
        if(j2_3 < count_5)
        {
        }
        else
        {
            break;
        }
        uint _S1838 = w_cs_list_0(&kernelContext_231);
        uint device* _S1839 = (&kernelContext_231)->work_0+(_S1838 + base_6 + j2_3);
        uint k_66 = *_S1839;
        uint _S1840 = st_f_0(*_S1839, 14U);
        if(((float4(*((&kernelContext_231)->lp_0+_S1840)) ).w) == 0.0f)
        {
            bool _S1841 = lp_factor_0(k_66, &kernelContext_231);
            _S1830 = !_S1841;
        }
        else
        {
            _S1830 = false;
        }
        if(_S1830)
        {
            (*((&kernelContext_231)->lp_0+_S1840))[int(3)] = 1.0f;
            uint _S1842 = lp_intact_0(k_66, &kernelContext_231);
            if(_S1842 != 0U)
            {
                uint _S1843 = atomic_fetch_or_explicit((&kernelContext_231)->atom_0+(_S1832 + 3U), 64U, memory_order_relaxed);
            }
        }
        j2_3 = j2_3 + 256U;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint _S1844 = group_uniform_0(clamp(2U * uint(ceil(32.0f * pow(float(max(count_5, 1U)), 0.3333333432674408f))), 256U, (&kernelContext_231)->params_0->gi_sweeps_0), t_20);
    uint sweep_1 = 0U;
    for(;;)
    {
        if(sweep_1 < _S1844)
        {
        }
        else
        {
            break;
        }
        j3_1 = t_20;
        for(;;)
        {
            if(j3_1 < count_5)
            {
            }
            else
            {
                break;
            }
            uint _S1845 = w_cs_list_0(&kernelContext_231);
            st_sweep_0(*((&kernelContext_231)->work_0+(_S1845 + base_6 + j3_1)), 14U, sweep_1 % 2U, (&kernelContext_231)->params_0->cs_c1_0, (&kernelContext_231)->params_0->cs_c2_0, &kernelContext_231);
            j3_1 = j3_1 + 256U;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        sweep_1 = sweep_1 + 1U;
    }
    if(((&kernelContext_231)->params_0->gi_mode_0) >= 3U)
    {
        gi_verdict_0(s_35, t_20, base_6, count_5, &kernelContext_231);
        return;
    }
    float scale_11 = (&kernelContext_231)->params_0->gi_scale_0;
    float scale_12;
    if(((&kernelContext_231)->params_0->gi_mode_0) == 2U)
    {
        float _S1846 = gi_factor_0(s_35, t_20, base_6, count_5, &kernelContext_231);
        float scale_13 = scale_11 * _S1846;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        scale_12 = scale_13;
    }
    else
    {
        scale_12 = scale_11;
    }
    uint _S1847 = atomic_load_explicit((&kernelContext_231)->atom_0+(_S1836 + 11U), memory_order_relaxed);
    float _S1848;
    if(_S1847 == 0U)
    {
        uint _S1849 = lp_body_0(s_35, &kernelContext_231);
        _S1848 = (float4(*((&kernelContext_231)->lp_0+(_S1849 + 4U))) ).x;
    }
    else
    {
        _S1848 = 0.0f;
    }
    thread Quat_0 sq_2;
    thread float3 s_origin_2;
    structure_pose_0(s_35, 7U * s_35, &sq_2, &s_origin_2, &kernelContext_231);
    thread Quat_0 _S1850 = sq_2;
    Quat_0 _S1851 = conj_0(&_S1850);
    uint _S1852 = lp_body_0(s_35, &kernelContext_231);
    float3 _S1853 = (float4(*((&kernelContext_231)->lp_0+(_S1852 + 2U))) ).xyz - s_origin_2;
    thread Quat_0 _S1854 = _S1851;
    float3 _S1855 = rotate_0(&_S1854, _S1853);
    j3_1 = t_20;
    for(;;)
    {
        if(j3_1 < count_5)
        {
        }
        else
        {
            break;
        }
        uint _S1856 = w_cs_list_0(&kernelContext_231);
        uint device* _S1857 = (&kernelContext_231)->work_0+(_S1856 + base_6 + j3_1);
        uint k_67 = *_S1857;
        float4 _S1858 = float4(*((&kernelContext_231)->ext_0+((&kernelContext_231)->params_0->ext_chunks_0 + 4U * *_S1857))) ;
        uint _S1859 = (as_type<uint>((_S1858.x)));
        uint _S1860 = (as_type<uint>((_S1858.y)));
        uint e_12 = 0U;
        for(;;)
        {
            if(e_12 < _S1860)
            {
            }
            else
            {
                break;
            }
            uint _S1861 = adj_bond_0(_S1859 + e_12, &kernelContext_231);
            if(((uint4(*((&kernelContext_231)->bonds_0+_S1861)) ).x) == k_67)
            {
                uint _S1862 = w_alive_0(&kernelContext_231);
                _S1830 = (*((&kernelContext_231)->work_0+(_S1862 + _S1861))) != 0U;
            }
            else
            {
                _S1830 = false;
            }
            if(_S1830)
            {
                gi_break_0(_S1861, s_35, scale_12, _S1855, _S1848, &kernelContext_231);
            }
            e_12 = e_12 + 1U;
        }
        j3_1 = j3_1 + 256U;
    }
    return;
}

bool crushable_0(uint k_68, KernelContext_0 thread* kernelContext_232)
{
    return ((as_type<uint>(((float4(*(kernelContext_232->crush_tab_0+(2U * k_68 + 1U))) ).z))) & 1U) != 0U;
}

uint crush_flags_0(uint k_69, KernelContext_0 thread* kernelContext_233)
{
    return (as_type<uint>(((float4(*(kernelContext_233->crush_rw_0+k_69)) ).w)));
}

void crush_record_0(uint k_70, float4 step_7, uint cause_0, KernelContext_0 thread* kernelContext_234)
{
    float4 _S1863 = float4(*(kernelContext_234->crush_rw_0+k_70)) ;
    uint flags_1 = (as_type<uint>((_S1863.w)));
    uint flags_2;
    if((step_7.w) != 0.0f)
    {
        uint _S1864 = ((flags_1 | 1U) | 2U) | (cause_0 << 4U);
        uint _S1865 = a_counters_1(kernelContext_234);
        uint _S1866 = atomic_fetch_add_explicit(kernelContext_234->atom_0+(_S1865 + 24U), 1U, memory_order_relaxed);
        flags_2 = _S1864;
    }
    else
    {
        flags_2 = flags_1;
    }
    *(kernelContext_234->crush_rw_0+k_70) = packed_float4(float4(step_7.x, max(_S1863.y, step_7.y), max(_S1863.z, step_7.z), (as_type<float>((flags_2))))) ;
    return;
}

[[kernel]] void fr_crush_blast(uint3 id_83 [[thread_position_in_grid]], FractureParams_0 constant* params_90 [[buffer(0)]], atomic<uint> device* atom_90 [[buffer(5)]], uint device* work_90 [[buffer(4)]], uint device* sort_90 [[buffer(11)]], packed_float4 device* loads_90 [[buffer(12)]], packed_float4 device* frames_90 [[buffer(6)]], packed_float4 device* bodies_90 [[buffer(7)]], packed_float4 device* chunks_90 [[buffer(1)]], Record_natural_0 device* manifolds_90 [[buffer(10)]], packed_uint4 device* bonds_90 [[buffer(2)]], uint device* args_90 [[buffer(13)]], uint device* info_90 [[buffer(15)]], ScanParams_0 constant* scan_90 [[buffer(14)]], packed_float4 device* parts_90 [[buffer(3)]], packed_float4 device* colliders_90 [[buffer(8)]], packed_uint4 device* collider_info_90 [[buffer(9)]], packed_float4 device* view_chunks_90 [[buffer(17)]], ViewParams_0 constant* view_90 [[buffer(16)]], packed_float4 device* objects_90 [[buffer(18)]], uint device* shot_bodies_90 [[buffer(20)]], float device* lines_90 [[buffer(19)]], packed_float4 device* geometry_90 [[buffer(21)]], packed_float4 device* shots_90 [[buffer(22)]], packed_float4 device* lp_90 [[buffer(24)]], packed_float4 device* ext_93 [[buffer(23)]], packed_float4 device* engine_contacts_90 [[buffer(25)]], CrushParams_0 constant* crush_90 [[buffer(28)]], packed_float4 device* crush_rw_90 [[buffer(27)]], packed_float4 device* crush_tab_90 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_235;
    (&kernelContext_235)->params_0 = params_90;
    (&kernelContext_235)->atom_0 = atom_90;
    (&kernelContext_235)->work_0 = work_90;
    (&kernelContext_235)->sort_0 = sort_90;
    (&kernelContext_235)->loads_0 = loads_90;
    (&kernelContext_235)->frames_0 = frames_90;
    (&kernelContext_235)->bodies_0 = bodies_90;
    (&kernelContext_235)->chunks_0 = chunks_90;
    (&kernelContext_235)->manifolds_0 = manifolds_90;
    (&kernelContext_235)->bonds_0 = bonds_90;
    (&kernelContext_235)->args_0 = args_90;
    (&kernelContext_235)->info_0 = info_90;
    (&kernelContext_235)->scan_0 = scan_90;
    (&kernelContext_235)->parts_0 = parts_90;
    (&kernelContext_235)->colliders_0 = colliders_90;
    (&kernelContext_235)->collider_info_0 = collider_info_90;
    (&kernelContext_235)->view_chunks_0 = view_chunks_90;
    (&kernelContext_235)->view_0 = view_90;
    (&kernelContext_235)->objects_0 = objects_90;
    (&kernelContext_235)->shot_bodies_0 = shot_bodies_90;
    (&kernelContext_235)->lines_0 = lines_90;
    (&kernelContext_235)->geometry_0 = geometry_90;
    (&kernelContext_235)->shots_0 = shots_90;
    (&kernelContext_235)->lp_0 = lp_90;
    (&kernelContext_235)->ext_0 = ext_93;
    (&kernelContext_235)->engine_contacts_0 = engine_contacts_90;
    (&kernelContext_235)->crush_0 = crush_90;
    (&kernelContext_235)->crush_rw_0 = crush_rw_90;
    (&kernelContext_235)->crush_tab_0 = crush_tab_90;
    threadgroup array<uint, int(1024)> g_scan_90;
    (&kernelContext_235)->g_scan_0 = &g_scan_90;
    threadgroup array<float, int(64)> g_il_best_90;
    (&kernelContext_235)->g_il_best_0 = &g_il_best_90;
    threadgroup array<float, int(256)> g_gi_x_90;
    (&kernelContext_235)->g_gi_x_0 = &g_gi_x_90;
    threadgroup array<float, int(256)> g_gi_m_90;
    (&kernelContext_235)->g_gi_m_0 = &g_gi_m_90;
    threadgroup array<uint, int(1280)> g_gi_lo_90;
    (&kernelContext_235)->g_gi_lo_0 = &g_gi_lo_90;
    threadgroup array<uint, int(1280)> g_gi_hi_90;
    (&kernelContext_235)->g_gi_hi_0 = &g_gi_hi_90;
    uint k_71 = id_83.x;
    bool _S1867;
    if(k_71 >= (params_90->chunk_count_0))
    {
        _S1867 = true;
    }
    else
    {
        _S1867 = ((&kernelContext_235)->crush_0->enabled_0) == 0U;
    }
    if(_S1867)
    {
        return;
    }
    float4 _S1868 = float4(*((&kernelContext_235)->crush_rw_0+((&kernelContext_235)->crush_0->r_blast_0 + k_71))) ;
    float _S1869 = _S1868.x;
    if(!(_S1869 > 0.0f))
    {
        _S1867 = !((_S1868.y) > 0.0f);
    }
    else
    {
        _S1867 = false;
    }
    if(_S1867)
    {
        _S1867 = !((_S1868.z) > 0.0f);
    }
    else
    {
        _S1867 = false;
    }
    if(_S1867)
    {
        return;
    }
    *((&kernelContext_235)->crush_rw_0+((&kernelContext_235)->crush_0->r_blast_0 + k_71)) = packed_float4(float4(0.0f) ) ;
    bool _S1870 = crushable_0(k_71, &kernelContext_235);
    if(!_S1870)
    {
        _S1867 = true;
    }
    else
    {
        uint _S1871 = crush_flags_0(k_71, &kernelContext_235);
        _S1867 = (_S1871 & 1U) != 0U;
    }
    if(_S1867)
    {
        return;
    }
    float d_31 = (float4(*((&kernelContext_235)->crush_rw_0+k_71)) ).x + _S1869;
    float4 step_8;
    if(d_31 >= 1.0f)
    {
        step_8 = float4(1.0f, _S1868.y, _S1868.z, 1.0f);
    }
    else
    {
        step_8 = float4(d_31, _S1868.y, _S1868.z, 0.0f);
    }
    crush_record_0(k_71, step_8, 3U, &kernelContext_235);
    return;
}

struct Sym_0
{
    float3 d_32;
    float3 o_12;
};

Sym_0 sym_zero_0()
{
    thread Sym_0 s_36;
    float3 _S1872 = float3(0.0f) ;
    (&s_36)->d_32 = _S1872;
    (&s_36)->o_12 = _S1872;
    return s_36;
}

Sym_0 sym_outer_0(float3 r_33, float3 f_16)
{
    thread Sym_0 s_37;
    (&s_37)->d_32 = r_33 * f_16;
    float _S1873 = r_33.x;
    float _S1874 = f_16.y;
    float _S1875 = r_33.y;
    float _S1876 = f_16.x;
    float _S1877 = f_16.z;
    float _S1878 = r_33.z;
    (&s_37)->o_12 = float3(0.5f)  * float3(_S1873 * _S1874 + _S1875 * _S1876, _S1873 * _S1877 + _S1878 * _S1876, _S1875 * _S1877 + _S1878 * _S1874);
    return s_37;
}

Sym_0 sym_add_0(const Sym_0 thread* a_14, const Sym_0 thread* b_56)
{
    thread Sym_0 s_38;
    (&s_38)->d_32 = a_14->d_32 + b_56->d_32;
    (&s_38)->o_12 = a_14->o_12 + b_56->o_12;
    return s_38;
}

void add_load_0(Sym_0 thread* w_11, float3 thread* f_sum_0, float4 thread* spread_0, float3 r_34, float3 f_17)
{
    Sym_0 _S1879 = sym_outer_0(r_34, f_17);
    thread Sym_0 _S1880 = *w_11;
    thread Sym_0 _S1881 = _S1879;
    Sym_0 _S1882 = sym_add_0(&_S1880, &_S1881);
    *w_11 = _S1882;
    *f_sum_0 = *f_sum_0 + f_17;
    float m_7 = length(f_17);
    *spread_0 = *spread_0 + float4(float3(m_7)  * r_34, m_7);
    return;
}

void flow_virial_0(uint k_72, const Quat_0 thread* q_32, float3 origin_9, float3 centre_1, Sym_0 thread* wf_0, float thread* total_0, KernelContext_0 thread* kernelContext_236)
{
    *wf_0 = sym_zero_0();
    *total_0 = 0.0f;
    float4 _S1883 = float4(*(kernelContext_236->crush_tab_0+(kernelContext_236->crush_0->t_adj_0 + k_72))) ;
    uint first_2 = (as_type<uint>((_S1883.x)));
    uint _S1884 = (as_type<uint>((_S1883.y)));
    uint j_18 = first_2;
    for(;;)
    {
        if(j_18 < (first_2 + _S1884))
        {
        }
        else
        {
            break;
        }
        uint bi_0 = (as_type<uint>(((float4(*(kernelContext_236->crush_tab_0+(kernelContext_236->crush_0->t_list_0 + j_18 / 4U))) )[j_18 % 4U])));
        uint _S1885 = w_alive_0(kernelContext_236);
        if((*(kernelContext_236->work_0+(_S1885 + bi_0))) == 0U)
        {
            j_18 = j_18 + 1U;
            continue;
        }
        float l_7 = (*(kernelContext_236->crush_rw_0+(kernelContext_236->crush_0->r_flow_0 + bi_0 / 4U)))[bi_0 % 4U];
        if(!(((*(kernelContext_236->crush_rw_0+(kernelContext_236->crush_0->r_flow_0 + bi_0 / 4U)))[bi_0 % 4U]) > 0.0f))
        {
            j_18 = j_18 + 1U;
            continue;
        }
        float3 _S1886 = rotate_0(q_32, (float4(*(kernelContext_236->crush_tab_0+(kernelContext_236->crush_0->t_bonds_0 + bi_0))) ).xyz);
        float3 r_35 = origin_9 + _S1886 - centre_1;
        float3 _S1887 = rotate_0(q_32, (float4(*(kernelContext_236->crush_tab_0+(kernelContext_236->crush_0->t_normal_0 + bi_0))) ).xyz);
        float3 out_n_0;
        if((dot(_S1887, r_35)) >= 0.0f)
        {
            out_n_0 = _S1887;
        }
        else
        {
            out_n_0 = - _S1887;
        }
        Sym_0 _S1888 = sym_outer_0(r_35, float3(- l_7)  * out_n_0);
        thread Sym_0 _S1889 = *wf_0;
        thread Sym_0 _S1890 = _S1888;
        Sym_0 _S1891 = sym_add_0(&_S1889, &_S1890);
        *wf_0 = _S1891;
        *total_0 = *total_0 + l_7;
        j_18 = j_18 + 1U;
    }
    return;
}

float4 bond_centroid_0(uint k_73, const Quat_0 thread* q_33, float3 origin_10, float3 centre_2, KernelContext_0 thread* kernelContext_237)
{
    float4 _S1892 = float4(*(kernelContext_237->crush_tab_0+(kernelContext_237->crush_0->t_adj_0 + k_73))) ;
    uint first_3 = (as_type<uint>((_S1892.x)));
    uint _S1893 = (as_type<uint>((_S1892.y)));
    float3 _S1894 = float3(0.0f) ;
    uint j_19 = first_3;
    float3 sum_6 = _S1894;
    float area_1 = 0.0f;
    for(;;)
    {
        if(j_19 < (first_3 + _S1893))
        {
        }
        else
        {
            break;
        }
        uint bi_1 = (as_type<uint>(((float4(*(kernelContext_237->crush_tab_0+(kernelContext_237->crush_0->t_list_0 + j_19 / 4U))) )[j_19 % 4U])));
        uint _S1895 = w_alive_0(kernelContext_237);
        if((*(kernelContext_237->work_0+(_S1895 + bi_1))) == 0U)
        {
            j_19 = j_19 + 1U;
            continue;
        }
        float4 _S1896 = float4(*(kernelContext_237->crush_tab_0+(kernelContext_237->crush_0->t_bonds_0 + bi_1))) ;
        float3 _S1897 = rotate_0(q_33, _S1896.xyz);
        float _S1898 = _S1896.w;
        float area_2 = area_1 + _S1898;
        sum_6 = sum_6 + float3(_S1898)  * (origin_10 + _S1897 - centre_2);
        area_1 = area_2;
        j_19 = j_19 + 1U;
    }
    if(area_1 > 0.0f)
    {
        sum_6 = sum_6 / float3(area_1) ;
    }
    else
    {
        sum_6 = _S1894;
    }
    return float4(sum_6, area_1);
}

Sym_0 balanced_0(const Sym_0 thread* w_12, float3 f_18, float4 spread_1, float4 bonds_91)
{
    float3 at_25;
    if((bonds_91.w) > 0.0f)
    {
        at_25 = bonds_91.xyz;
    }
    else
    {
        float _S1899 = spread_1.w;
        if(_S1899 > 0.0f)
        {
            at_25 = spread_1.xyz / float3(_S1899) ;
        }
        else
        {
            at_25 = float3(0.0f) ;
        }
    }
    thread Sym_0 _S1900 = sym_outer_0(at_25, - f_18);
    Sym_0 _S1901 = sym_add_0(w_12, &_S1900);
    return _S1901;
}

float sym_norm2_0(const Sym_0 thread* s_39)
{
    return dot(s_39->d_32, s_39->d_32) + 2.0f * dot(s_39->o_12, s_39->o_12);
}

float2 crush_invariants_0(const Sym_0 thread* v_19, float volume_0)
{
    float inv_4 = 1.0f / volume_0;
    float xx_0 = v_19->d_32.x * inv_4;
    float yy_0 = v_19->d_32.y * inv_4;
    float zz_0 = v_19->d_32.z * inv_4;
    float xy_0 = v_19->o_12.x * inv_4;
    float xz_0 = v_19->o_12.y * inv_4;
    float yz_0 = v_19->o_12.z * inv_4;
    float p_25 = - (xx_0 + yy_0 + zz_0) / 3.0f;
    float dx_0 = xx_0 + p_25;
    float dy_0 = yy_0 + p_25;
    float dz_0 = zz_0 + p_25;
    return float2(p_25, sqrt(1.5f * max(dx_0 * dx_0 + dy_0 * dy_0 + dz_0 * dz_0 + 2.0f * (xy_0 * xy_0 + xz_0 * xz_0 + yz_0 * yz_0), 0.0f)));
}

float crush_excess_0(float2 pq_0, float4 m0_0)
{
    float _S1902 = pq_0.x;
    if(!(_S1902 > 0.0f))
    {
        return 0.0f;
    }
    float _S1903 = max(pq_0.y - (m0_0.y + m0_0.z * _S1902), _S1902 - m0_0.x);
    float _S1904;
    if(_S1903 > 0.0f)
    {
        _S1904 = _S1903;
    }
    else
    {
        _S1904 = 0.0f;
    }
    return _S1904;
}

float4 crush_two_0(const Sym_0 thread* a_15, float dt_a_0, const Sym_0 thread* b_57, float dt_b_0, uint k_74, float damage_2, KernelContext_0 thread* kernelContext_238)
{
    uint _S1905 = 2U * k_74;
    float4 _S1906 = float4(*(kernelContext_238->crush_tab_0+_S1905)) ;
    float4 _S1907 = float4(*(kernelContext_238->crush_tab_0+(_S1905 + 1U))) ;
    float _S1908 = _S1907.y;
    float2 _S1909 = crush_invariants_0(a_15, _S1908);
    float2 _S1910 = crush_invariants_0(b_57, _S1908);
    float ea_0 = crush_excess_0(_S1909, _S1906);
    bool _S1911 = dt_b_0 > 0.0f;
    float eb_0;
    if(_S1911)
    {
        eb_0 = crush_excess_0(_S1910, _S1906);
    }
    else
    {
        eb_0 = 0.0f;
    }
    float d_33 = damage_2 + (ea_0 * ea_0 * dt_a_0 + eb_0 * eb_0 * dt_b_0) / (_S1907.x * _S1906.w);
    float2 peak_2;
    if(_S1911)
    {
        peak_2 = max(_S1909, _S1910);
    }
    else
    {
        peak_2 = _S1909;
    }
    if(d_33 >= 1.0f)
    {
        return float4(1.0f, peak_2, 1.0f);
    }
    return float4(d_33, peak_2, 0.0f);
}

void crush_loads_flow_0(uint k_75, KernelContext_0 thread* kernelContext_239)
{
    uint _S1912 = body_of_0(k_75, kernelContext_239);
    uint b_58 = 7U * _S1912;
    thread Quat_0 q_34;
    thread float3 origin_11;
    structure_pose_0(_S1912, b_58, &q_34, &origin_11, kernelContext_239);
    uint _S1913 = 4U * k_75;
    float4 _S1914 = float4(*(kernelContext_239->chunks_0+_S1913)) ;
    float4 _S1915 = float4(*(kernelContext_239->chunks_0+(_S1913 + 3U))) ;
    float3 _S1916 = _S1914.xyz;
    thread Quat_0 _S1917 = q_34;
    float3 _S1918 = rotate_0(&_S1917, _S1916);
    float3 centre_3 = origin_11 + _S1918;
    float inv_mass_9 = (float4(*(kernelContext_239->bodies_0+b_58)) ).w;
    float _S1919;
    if(inv_mass_9 > 0.0f)
    {
        _S1919 = 1.0f / inv_mass_9;
    }
    else
    {
        _S1919 = float_bits_0(2139095040U);
    }
    float dt_2 = kernelContext_239->params_0->dt_0;
    Sym_0 _S1920 = sym_zero_0();
    thread Sym_0 wa_0 = _S1920;
    float3 _S1921 = float3(0.0f) ;
    thread float3 fa_0 = _S1921;
    float4 _S1922 = float4(0.0f) ;
    thread float4 sa_0 = _S1922;
    thread Sym_0 wb_0 = _S1920;
    thread float3 fb_1 = _S1921;
    thread float4 sb_3 = _S1922;
    uint _S1923 = kernelContext_239->sort_0[k_75];
    uint _S1924 = kernelContext_239->sort_0[kernelContext_239->params_0->chunk_count_0 + 1U + k_75];
    float tau_5 = 0.0f;
    uint i_30 = 0U;
    for(;;)
    {
        if(i_30 < _S1924)
        {
        }
        else
        {
            break;
        }
        Record_natural_0 r_36 = kernelContext_239->manifolds_0[_S1923 + i_30];
        float4 _S1925 = float4(r_36.impulse_0) ;
        float3 _S1926 = _S1925.xyz;
        float j_20 = length(_S1926);
        if(j_20 == 0.0f)
        {
            i_30 = i_30 + 1U;
            continue;
        }
        float4 _S1927 = float4(r_36.other_0) ;
        float m_other_2 = _S1927.x;
        float m_8;
        if(isinf(_S1919))
        {
            if(isinf(m_other_2))
            {
                m_8 = _S1914.w;
            }
            else
            {
                m_8 = m_other_2;
            }
        }
        else
        {
            if(isinf(m_other_2))
            {
                m_8 = _S1919;
            }
            else
            {
                m_8 = _S1919 * m_other_2 / (_S1919 + m_other_2);
            }
        }
        float _S1928 = _S1925.w;
        float _S1929 = min(j_20, 2.0f * m_8 * max(_S1928 - kernelContext_239->params_0->band_0, 0.0f));
        float3 rr_0 = (float4(r_36.point_0) ).xyz - centre_3;
        float3 dir_1 = _S1926 / float3(j_20) ;
        if(_S1929 < j_20)
        {
            add_load_0(&wa_0, &fa_0, &sa_0, rr_0, dir_1 * float3(((j_20 - _S1929) / dt_2)) );
        }
        float tau_6;
        if(_S1929 > 0.0f)
        {
            float _S1930 = _S1915.y;
            float duration_2 = hertz_duration_0(m_8, min(_S1927.z, _S1915.z), 1.0f / ((1.0f - _S1930 * _S1930) / _S1915.x + 1.0f / _S1927.y), _S1928);
            add_load_0(&wb_0, &fb_1, &sb_3, rr_0, dir_1 * float3((3.14159274101257324f * _S1929 / (2.0f * duration_2))) );
            tau_6 = max(tau_5, min(duration_2, dt_2));
        }
        else
        {
            tau_6 = tau_5;
        }
        tau_5 = tau_6;
        i_30 = i_30 + 1U;
    }
    uint _S1931 = frame_parity_0(kernelContext_239);
    uint _S1932 = w_pulses_0(kernelContext_239);
    uint _S1933 = _S1932 + _S1913 + 2U * _S1931;
    uint off_1 = *(kernelContext_239->work_0+_S1933);
    uint _S1934 = *(kernelContext_239->work_0+(_S1933 + 1U));
    uint _S1935 = l_pool_0(_S1931, kernelContext_239);
    uint _S1936 = _S1935 + 3U * off_1;
    uint p_26 = 0U;
    for(;;)
    {
        if(p_26 < _S1934)
        {
        }
        else
        {
            break;
        }
        uint _S1937 = _S1936 + 3U * p_26;
        float4 _S1938 = float4(*(kernelContext_239->loads_0+_S1937)) ;
        float4 _S1939 = float4(*(kernelContext_239->loads_0+(_S1937 + 1U))) ;
        float4 _S1940 = float4(*(kernelContext_239->loads_0+(_S1937 + 2U))) ;
        float mean_2 = pulse_mean_0(_S1938.x, _S1938.y, _S1938.z, _S1938.w, _S1939.w, dt_2);
        if(mean_2 != 0.0f)
        {
            add_load_0(&wa_0, &fa_0, &sa_0, _S1939.xyz - centre_3, _S1940.xyz * float3(mean_2) );
        }
        p_26 = p_26 + 1U;
    }
    thread Quat_0 _S1941 = q_34;
    thread Sym_0 wf_1;
    thread float flow_total_0;
    flow_virial_0(k_75, &_S1941, origin_11, centre_3, &wf_1, &flow_total_0, kernelContext_239);
    bool contact_25;
    if((sa_0.w) > 0.0f)
    {
        contact_25 = true;
    }
    else
    {
        contact_25 = (sb_3.w) > 0.0f;
    }
    bool _S1942;
    if(!contact_25)
    {
        _S1942 = !(flow_total_0 > 0.0f);
    }
    else
    {
        _S1942 = false;
    }
    if(_S1942)
    {
        return;
    }
    Sym_0 _S1943 = wf_1;
    Sym_0 _S1944 = wf_1;
    Sym_0 peak_contact_0;
    Sym_0 base_7;
    Sym_0 peak_3;
    if(contact_25)
    {
        thread Quat_0 _S1945 = q_34;
        float4 _S1946 = bond_centroid_0(k_75, &_S1945, origin_11, centre_3, kernelContext_239);
        thread Sym_0 _S1947 = wa_0;
        Sym_0 _S1948 = balanced_0(&_S1947, fa_0, sa_0, _S1946);
        thread Sym_0 _S1949 = _S1948;
        thread Sym_0 _S1950 = wf_1;
        Sym_0 _S1951 = sym_add_0(&_S1949, &_S1950);
        thread Sym_0 _S1952 = wa_0;
        thread Sym_0 _S1953 = wb_0;
        Sym_0 _S1954 = sym_add_0(&_S1952, &_S1953);
        float3 _S1955 = fa_0 + fb_1;
        float4 _S1956 = sa_0 + sb_3;
        thread Sym_0 _S1957 = _S1954;
        Sym_0 _S1958 = balanced_0(&_S1957, _S1955, _S1956, _S1946);
        thread Sym_0 _S1959 = _S1958;
        thread Sym_0 _S1960 = wf_1;
        Sym_0 _S1961 = sym_add_0(&_S1959, &_S1960);
        peak_contact_0 = _S1958;
        base_7 = _S1951;
        peak_3 = _S1961;
    }
    else
    {
        peak_contact_0 = _S1920;
        base_7 = _S1943;
        peak_3 = _S1944;
    }
    thread Sym_0 _S1962 = wf_1;
    float _S1963 = sym_norm2_0(&_S1962);
    thread Sym_0 _S1964 = peak_contact_0;
    float _S1965 = sym_norm2_0(&_S1964);
    uint cause_1;
    if(_S1963 >= _S1965)
    {
        cause_1 = 4U;
    }
    else
    {
        cause_1 = 1U;
    }
    float _S1966 = dt_2 - tau_5;
    float _S1967 = (float4(*(kernelContext_239->crush_rw_0+k_75)) ).x;
    thread Sym_0 _S1968 = base_7;
    thread Sym_0 _S1969 = peak_3;
    float4 _S1970 = crush_two_0(&_S1968, _S1966, &_S1969, tau_5, k_75, _S1967, kernelContext_239);
    crush_record_0(k_75, _S1970, cause_1, kernelContext_239);
    return;
}

Sym_0 sym_rotated_0(const Quat_0 thread* q_35, float3 d_34, float3 o_13)
{
    float _S1971 = o_13.x;
    float _S1972 = o_13.y;
    float _S1973 = o_13.z;
    matrix<float,int(3),int(3)>  s_40 = matrix<float,int(3),int(3)> (d_34.x, _S1971, _S1972, _S1971, d_34.y, _S1973, _S1972, _S1973, d_34.z);
    float3 _S1974 = rotate_0(q_35, float3(1.0f, 0.0f, 0.0f));
    float3 _S1975 = rotate_0(q_35, float3(0.0f, 1.0f, 0.0f));
    float3 _S1976 = rotate_0(q_35, float3(0.0f, 0.0f, 1.0f));
    matrix<float,int(3),int(3)>  r_37 = matrix<float,int(3),int(3)> (_S1974.x, _S1975.x, _S1976.x, _S1974.y, _S1975.y, _S1976.y, _S1974.z, _S1975.z, _S1976.z);
    matrix<float,int(3),int(3)>  w_13 = (((transpose(r_37)) * ((((s_40) * (r_37))))));
    thread Sym_0 out_s_0;
    (&out_s_0)->d_32 = float3(w_13[int(0)][int(0)], w_13[int(1)][int(1)], w_13[int(2)][int(2)]);
    (&out_s_0)->o_12 = float3(w_13[int(0)][int(1)], w_13[int(0)][int(2)], w_13[int(1)][int(2)]);
    return out_s_0;
}

[[kernel]] void fr_crush_loads(uint3 id_84 [[thread_position_in_grid]], FractureParams_0 constant* params_91 [[buffer(0)]], atomic<uint> device* atom_91 [[buffer(5)]], uint device* work_91 [[buffer(4)]], uint device* sort_91 [[buffer(11)]], packed_float4 device* loads_91 [[buffer(12)]], packed_float4 device* frames_91 [[buffer(6)]], packed_float4 device* bodies_91 [[buffer(7)]], packed_float4 device* chunks_91 [[buffer(1)]], Record_natural_0 device* manifolds_91 [[buffer(10)]], packed_uint4 device* bonds_92 [[buffer(2)]], uint device* args_91 [[buffer(13)]], uint device* info_91 [[buffer(15)]], ScanParams_0 constant* scan_91 [[buffer(14)]], packed_float4 device* parts_91 [[buffer(3)]], packed_float4 device* colliders_91 [[buffer(8)]], packed_uint4 device* collider_info_91 [[buffer(9)]], packed_float4 device* view_chunks_91 [[buffer(17)]], ViewParams_0 constant* view_91 [[buffer(16)]], packed_float4 device* objects_91 [[buffer(18)]], uint device* shot_bodies_91 [[buffer(20)]], float device* lines_91 [[buffer(19)]], packed_float4 device* geometry_91 [[buffer(21)]], packed_float4 device* shots_91 [[buffer(22)]], packed_float4 device* lp_91 [[buffer(24)]], packed_float4 device* ext_94 [[buffer(23)]], packed_float4 device* engine_contacts_91 [[buffer(25)]], CrushParams_0 constant* crush_91 [[buffer(28)]], packed_float4 device* crush_rw_91 [[buffer(27)]], packed_float4 device* crush_tab_91 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_240;
    (&kernelContext_240)->params_0 = params_91;
    (&kernelContext_240)->atom_0 = atom_91;
    (&kernelContext_240)->work_0 = work_91;
    (&kernelContext_240)->sort_0 = sort_91;
    (&kernelContext_240)->loads_0 = loads_91;
    (&kernelContext_240)->frames_0 = frames_91;
    (&kernelContext_240)->bodies_0 = bodies_91;
    (&kernelContext_240)->chunks_0 = chunks_91;
    (&kernelContext_240)->manifolds_0 = manifolds_91;
    (&kernelContext_240)->bonds_0 = bonds_92;
    (&kernelContext_240)->args_0 = args_91;
    (&kernelContext_240)->info_0 = info_91;
    (&kernelContext_240)->scan_0 = scan_91;
    (&kernelContext_240)->parts_0 = parts_91;
    (&kernelContext_240)->colliders_0 = colliders_91;
    (&kernelContext_240)->collider_info_0 = collider_info_91;
    (&kernelContext_240)->view_chunks_0 = view_chunks_91;
    (&kernelContext_240)->view_0 = view_91;
    (&kernelContext_240)->objects_0 = objects_91;
    (&kernelContext_240)->shot_bodies_0 = shot_bodies_91;
    (&kernelContext_240)->lines_0 = lines_91;
    (&kernelContext_240)->geometry_0 = geometry_91;
    (&kernelContext_240)->shots_0 = shots_91;
    (&kernelContext_240)->lp_0 = lp_91;
    (&kernelContext_240)->ext_0 = ext_94;
    (&kernelContext_240)->engine_contacts_0 = engine_contacts_91;
    (&kernelContext_240)->crush_0 = crush_91;
    (&kernelContext_240)->crush_rw_0 = crush_rw_91;
    (&kernelContext_240)->crush_tab_0 = crush_tab_91;
    threadgroup array<uint, int(1024)> g_scan_91;
    (&kernelContext_240)->g_scan_0 = &g_scan_91;
    threadgroup array<float, int(64)> g_il_best_91;
    (&kernelContext_240)->g_il_best_0 = &g_il_best_91;
    threadgroup array<float, int(256)> g_gi_x_91;
    (&kernelContext_240)->g_gi_x_0 = &g_gi_x_91;
    threadgroup array<float, int(256)> g_gi_m_91;
    (&kernelContext_240)->g_gi_m_0 = &g_gi_m_91;
    threadgroup array<uint, int(1280)> g_gi_lo_91;
    (&kernelContext_240)->g_gi_lo_0 = &g_gi_lo_91;
    threadgroup array<uint, int(1280)> g_gi_hi_91;
    (&kernelContext_240)->g_gi_hi_0 = &g_gi_hi_91;
    uint k_76 = id_84.x;
    bool _S1977;
    if(k_76 >= (params_91->chunk_count_0))
    {
        _S1977 = true;
    }
    else
    {
        _S1977 = ((&kernelContext_240)->crush_0->enabled_0) == 0U;
    }
    if(_S1977)
    {
        _S1977 = true;
    }
    else
    {
        bool _S1978 = crushable_0(k_76, &kernelContext_240);
        _S1977 = !_S1978;
    }
    if(_S1977)
    {
        _S1977 = true;
    }
    else
    {
        uint _S1979 = crush_flags_0(k_76, &kernelContext_240);
        _S1977 = (_S1979 & 1U) != 0U;
    }
    if(_S1977)
    {
        return;
    }
    if(((&kernelContext_240)->crush_0->flow_0) != 0U)
    {
        crush_loads_flow_0(k_76, &kernelContext_240);
        return;
    }
    uint count_6 = (&kernelContext_240)->sort_0[params_91->chunk_count_0 + 1U + k_76];
    uint _S1980 = frame_parity_0(&kernelContext_240);
    uint _S1981 = w_pulses_0(&kernelContext_240);
    uint _S1982 = 4U * k_76;
    uint _S1983 = _S1981 + _S1982 + 2U * _S1980;
    uint off_2 = *((&kernelContext_240)->work_0+_S1983);
    uint carried_1 = *((&kernelContext_240)->work_0+(_S1983 + 1U));
    if(count_6 == 0U)
    {
        _S1977 = carried_1 == 0U;
    }
    else
    {
        _S1977 = false;
    }
    if(_S1977)
    {
        _S1977 = ((&kernelContext_240)->crush_0->bond_virial_0) == 0U;
    }
    else
    {
        _S1977 = false;
    }
    if(_S1977)
    {
        return;
    }
    uint _S1984 = body_of_0(k_76, &kernelContext_240);
    uint b_59 = 7U * _S1984;
    thread Quat_0 q_36;
    thread float3 origin_12;
    structure_pose_0(_S1984, b_59, &q_36, &origin_12, &kernelContext_240);
    float4 _S1985 = float4(*((&kernelContext_240)->chunks_0+_S1982)) ;
    float4 _S1986 = float4(*((&kernelContext_240)->chunks_0+(_S1982 + 3U))) ;
    float3 _S1987 = _S1985.xyz;
    thread Quat_0 _S1988 = q_36;
    float3 _S1989 = rotate_0(&_S1988, _S1987);
    float3 centre_4 = origin_12 + _S1989;
    float inv_mass_10 = (float4(*((&kernelContext_240)->bodies_0+b_59)) ).w;
    float _S1990;
    if(inv_mass_10 > 0.0f)
    {
        _S1990 = 1.0f / inv_mass_10;
    }
    else
    {
        _S1990 = float_bits_0(2139095040U);
    }
    float dt_3 = (&kernelContext_240)->params_0->dt_0;
    Sym_0 _S1991 = sym_zero_0();
    thread Sym_0 wa_1 = _S1991;
    float3 _S1992 = float3(0.0f) ;
    thread float3 fa_1 = _S1992;
    float4 _S1993 = float4(0.0f) ;
    thread float4 sa_1 = _S1993;
    thread Sym_0 wb_1 = _S1991;
    thread float3 fb_2 = _S1992;
    thread float4 sb_4 = _S1993;
    uint _S1994 = (&kernelContext_240)->sort_0[k_76];
    float tau_7 = 0.0f;
    uint i_31 = 0U;
    for(;;)
    {
        if(i_31 < count_6)
        {
        }
        else
        {
            break;
        }
        Record_natural_0 r_38 = (&kernelContext_240)->manifolds_0[_S1994 + i_31];
        float4 _S1995 = float4(r_38.impulse_0) ;
        float3 _S1996 = _S1995.xyz;
        float j_21 = length(_S1996);
        if(j_21 == 0.0f)
        {
            i_31 = i_31 + 1U;
            continue;
        }
        float4 _S1997 = float4(r_38.other_0) ;
        float m_other_3 = _S1997.x;
        float m_9;
        if(isinf(_S1990))
        {
            if(isinf(m_other_3))
            {
                m_9 = _S1985.w;
            }
            else
            {
                m_9 = m_other_3;
            }
        }
        else
        {
            if(isinf(m_other_3))
            {
                m_9 = _S1990;
            }
            else
            {
                m_9 = _S1990 * m_other_3 / (_S1990 + m_other_3);
            }
        }
        float _S1998 = _S1995.w;
        float _S1999 = min(j_21, 2.0f * m_9 * max(_S1998 - (&kernelContext_240)->params_0->band_0, 0.0f));
        float3 rr_1 = (float4(r_38.point_0) ).xyz - centre_4;
        float3 dir_2 = _S1996 / float3(j_21) ;
        if(_S1999 < j_21)
        {
            add_load_0(&wa_1, &fa_1, &sa_1, rr_1, dir_2 * float3(((j_21 - _S1999) / dt_3)) );
        }
        float tau_8;
        if(_S1999 > 0.0f)
        {
            float _S2000 = _S1986.y;
            float duration_3 = hertz_duration_0(m_9, min(_S1997.z, _S1986.z), 1.0f / ((1.0f - _S2000 * _S2000) / _S1986.x + 1.0f / _S1997.y), _S1998);
            add_load_0(&wb_1, &fb_2, &sb_4, rr_1, dir_2 * float3((3.14159274101257324f * _S1999 / (2.0f * duration_3))) );
            tau_8 = max(tau_7, min(duration_3, dt_3));
        }
        else
        {
            tau_8 = tau_7;
        }
        tau_7 = tau_8;
        i_31 = i_31 + 1U;
    }
    uint _S2001 = l_pool_0(_S1980, &kernelContext_240);
    uint _S2002 = _S2001 + 3U * off_2;
    uint p_27 = 0U;
    for(;;)
    {
        if(p_27 < carried_1)
        {
        }
        else
        {
            break;
        }
        uint _S2003 = _S2002 + 3U * p_27;
        float4 _S2004 = float4(*((&kernelContext_240)->loads_0+_S2003)) ;
        float4 _S2005 = float4(*((&kernelContext_240)->loads_0+(_S2003 + 1U))) ;
        float4 _S2006 = float4(*((&kernelContext_240)->loads_0+(_S2003 + 2U))) ;
        float mean_3 = pulse_mean_0(_S2004.x, _S2004.y, _S2004.z, _S2004.w, _S2005.w, dt_3);
        if(mean_3 != 0.0f)
        {
            add_load_0(&wa_1, &fa_1, &sa_1, _S2005.xyz - centre_4, _S2006.xyz * float3(mean_3) );
        }
        p_27 = p_27 + 1U;
    }
    if(((&kernelContext_240)->crush_0->bond_virial_0) != 0U)
    {
        uint _S2007 = 2U * k_76;
        float3 _S2008 = (float4(*((&kernelContext_240)->crush_rw_0+((&kernelContext_240)->crush_0->r_virial_0 + _S2007))) ).xyz;
        float3 _S2009 = (float4(*((&kernelContext_240)->crush_rw_0+((&kernelContext_240)->crush_0->r_virial_0 + _S2007 + 1U))) ).xyz;
        thread Quat_0 _S2010 = q_36;
        Sym_0 _S2011 = sym_rotated_0(&_S2010, _S2008, _S2009);
        thread Sym_0 _S2012 = wa_1;
        thread Sym_0 _S2013 = _S2011;
        Sym_0 _S2014 = sym_add_0(&_S2012, &_S2013);
        thread Sym_0 _S2015 = wa_1;
        thread Sym_0 _S2016 = wb_1;
        Sym_0 _S2017 = sym_add_0(&_S2015, &_S2016);
        thread Sym_0 _S2018 = _S2017;
        thread Sym_0 _S2019 = _S2011;
        Sym_0 _S2020 = sym_add_0(&_S2018, &_S2019);
        float _S2021 = dt_3 - tau_7;
        float _S2022 = (float4(*((&kernelContext_240)->crush_rw_0+k_76)) ).x;
        thread Sym_0 _S2023 = _S2014;
        thread Sym_0 _S2024 = _S2020;
        float4 _S2025 = crush_two_0(&_S2023, _S2021, &_S2024, tau_7, k_76, _S2022, &kernelContext_240);
        crush_record_0(k_76, _S2025, 1U, &kernelContext_240);
        return;
    }
    if(!((sa_1.w) > 0.0f))
    {
        _S1977 = !((sb_4.w) > 0.0f);
    }
    else
    {
        _S1977 = false;
    }
    if(_S1977)
    {
        return;
    }
    thread Quat_0 _S2026 = q_36;
    float4 _S2027 = bond_centroid_0(k_76, &_S2026, origin_12, centre_4, &kernelContext_240);
    thread Sym_0 _S2028 = wa_1;
    Sym_0 _S2029 = balanced_0(&_S2028, fa_1, sa_1, _S2027);
    thread Sym_0 _S2030 = wa_1;
    thread Sym_0 _S2031 = wb_1;
    Sym_0 _S2032 = sym_add_0(&_S2030, &_S2031);
    float3 _S2033 = fa_1 + fb_2;
    float4 _S2034 = sa_1 + sb_4;
    thread Sym_0 _S2035 = _S2032;
    Sym_0 _S2036 = balanced_0(&_S2035, _S2033, _S2034, _S2027);
    float _S2037 = dt_3 - tau_7;
    float _S2038 = (float4(*((&kernelContext_240)->crush_rw_0+k_76)) ).x;
    thread Sym_0 _S2039 = _S2029;
    thread Sym_0 _S2040 = _S2036;
    float4 _S2041 = crush_two_0(&_S2039, _S2037, &_S2040, tau_7, k_76, _S2038, &kernelContext_240);
    crush_record_0(k_76, _S2041, 1U, &kernelContext_240);
    return;
}

uint a_cover_0(KernelContext_0 thread* kernelContext_241)
{
    uint _S2042 = a_moved_0(kernelContext_241);
    return _S2042 + 2U * kernelContext_241->params_0->ev_moved_cap_0 + kernelContext_241->params_0->chunk_count_0;
}

[[kernel]] void fr_strike_patch(uint3 id_85 [[thread_position_in_grid]], FractureParams_0 constant* params_92 [[buffer(0)]], atomic<uint> device* atom_92 [[buffer(5)]], uint device* work_92 [[buffer(4)]], uint device* sort_92 [[buffer(11)]], packed_float4 device* loads_92 [[buffer(12)]], packed_float4 device* frames_92 [[buffer(6)]], packed_float4 device* bodies_92 [[buffer(7)]], packed_float4 device* chunks_92 [[buffer(1)]], Record_natural_0 device* manifolds_92 [[buffer(10)]], packed_uint4 device* bonds_93 [[buffer(2)]], uint device* args_92 [[buffer(13)]], uint device* info_92 [[buffer(15)]], ScanParams_0 constant* scan_92 [[buffer(14)]], packed_float4 device* parts_92 [[buffer(3)]], packed_float4 device* colliders_92 [[buffer(8)]], packed_uint4 device* collider_info_92 [[buffer(9)]], packed_float4 device* view_chunks_92 [[buffer(17)]], ViewParams_0 constant* view_92 [[buffer(16)]], packed_float4 device* objects_92 [[buffer(18)]], uint device* shot_bodies_92 [[buffer(20)]], float device* lines_92 [[buffer(19)]], packed_float4 device* geometry_92 [[buffer(21)]], packed_float4 device* shots_92 [[buffer(22)]], packed_float4 device* lp_92 [[buffer(24)]], packed_float4 device* ext_95 [[buffer(23)]], packed_float4 device* engine_contacts_92 [[buffer(25)]], CrushParams_0 constant* crush_92 [[buffer(28)]], packed_float4 device* crush_rw_92 [[buffer(27)]], packed_float4 device* crush_tab_92 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_242;
    (&kernelContext_242)->params_0 = params_92;
    (&kernelContext_242)->atom_0 = atom_92;
    (&kernelContext_242)->work_0 = work_92;
    (&kernelContext_242)->sort_0 = sort_92;
    (&kernelContext_242)->loads_0 = loads_92;
    (&kernelContext_242)->frames_0 = frames_92;
    (&kernelContext_242)->bodies_0 = bodies_92;
    (&kernelContext_242)->chunks_0 = chunks_92;
    (&kernelContext_242)->manifolds_0 = manifolds_92;
    (&kernelContext_242)->bonds_0 = bonds_93;
    (&kernelContext_242)->args_0 = args_92;
    (&kernelContext_242)->info_0 = info_92;
    (&kernelContext_242)->scan_0 = scan_92;
    (&kernelContext_242)->parts_0 = parts_92;
    (&kernelContext_242)->colliders_0 = colliders_92;
    (&kernelContext_242)->collider_info_0 = collider_info_92;
    (&kernelContext_242)->view_chunks_0 = view_chunks_92;
    (&kernelContext_242)->view_0 = view_92;
    (&kernelContext_242)->objects_0 = objects_92;
    (&kernelContext_242)->shot_bodies_0 = shot_bodies_92;
    (&kernelContext_242)->lines_0 = lines_92;
    (&kernelContext_242)->geometry_0 = geometry_92;
    (&kernelContext_242)->shots_0 = shots_92;
    (&kernelContext_242)->lp_0 = lp_92;
    (&kernelContext_242)->ext_0 = ext_95;
    (&kernelContext_242)->engine_contacts_0 = engine_contacts_92;
    (&kernelContext_242)->crush_0 = crush_92;
    (&kernelContext_242)->crush_rw_0 = crush_rw_92;
    (&kernelContext_242)->crush_tab_0 = crush_tab_92;
    threadgroup array<uint, int(1024)> g_scan_92;
    (&kernelContext_242)->g_scan_0 = &g_scan_92;
    threadgroup array<float, int(64)> g_il_best_92;
    (&kernelContext_242)->g_il_best_0 = &g_il_best_92;
    threadgroup array<float, int(256)> g_gi_x_92;
    (&kernelContext_242)->g_gi_x_0 = &g_gi_x_92;
    threadgroup array<float, int(256)> g_gi_m_92;
    (&kernelContext_242)->g_gi_m_0 = &g_gi_m_92;
    threadgroup array<uint, int(1280)> g_gi_lo_92;
    (&kernelContext_242)->g_gi_lo_0 = &g_gi_lo_92;
    threadgroup array<uint, int(1280)> g_gi_hi_92;
    (&kernelContext_242)->g_gi_hi_0 = &g_gi_hi_92;
    uint b_60 = id_85.x;
    bool _S2043;
    if(b_60 >= (params_92->body_count_0))
    {
        _S2043 = true;
    }
    else
    {
        _S2043 = ((&kernelContext_242)->params_0->shot_count_0) == 0U;
    }
    if(_S2043)
    {
        _S2043 = true;
    }
    else
    {
        _S2043 = ((&kernelContext_242)->crush_0->enabled_0) == 0U;
    }
    if(_S2043)
    {
        return;
    }
    uint bill_0 = (&kernelContext_242)->crush_0->r_bill_0 + 4U * b_60;
    packed_float4 _S2044 = packed_float4(float4(0.0f) ) ;
    *((&kernelContext_242)->crush_rw_0+bill_0) = _S2044;
    uint _S2045 = bill_0 + 3U;
    *((&kernelContext_242)->crush_rw_0+_S2045) = _S2044;
    thread uint shot_11;
    bool _S2046 = struck_0(b_60, &shot_11, &kernelContext_242);
    if(!_S2046)
    {
        return;
    }
    uint _S2047 = a_strike_0(&kernelContext_242);
    uint _S2048 = _S2047 + 9U * b_60;
    uint k_77 = atomic_load_explicit((&kernelContext_242)->atom_0+(_S2048 + 8U), memory_order_relaxed);
    uint _S2049 = atomic_load_explicit((&kernelContext_242)->atom_0+(_S2048 + 6U), memory_order_relaxed);
    float t_in_10 = (as_type<float>((_S2049)));
    if(!(t_in_10 <= ((&kernelContext_242)->params_0->dt_0)))
    {
        _S2043 = true;
    }
    else
    {
        _S2043 = k_77 == 4294967295U;
    }
    if(_S2043)
    {
        return;
    }
    uint _S2050 = strike_at_0(b_60, &kernelContext_242);
    float4 _S2051 = float4(*((&kernelContext_242)->frames_0+_S2050)) ;
    float3 _S2052 = (float4(*((&kernelContext_242)->frames_0+(_S2050 + 1U))) ).xyz;
    float speed_15 = length(_S2052);
    float3 d_35 = _S2052 / float3(max(speed_15, 9.999999960041972e-13f)) ;
    float4 _S2053 = float4(*((&kernelContext_242)->shots_0+5U * shot_11)) ;
    float _S2054 = shot_lead_0(shot_11, d_35, &kernelContext_242);
    float _S2055 = max(_S2053.z, 0.00100000004749745f);
    float m_imp_1 = _S2053.w;
    float inv_mass_11 = (float4(*((&kernelContext_242)->bodies_0+7U * b_60)) ).w;
    bool _S2056 = inv_mass_11 == 0.0f;
    float m_body_2;
    if(_S2056)
    {
        m_body_2 = 0.0f;
    }
    else
    {
        m_body_2 = 1.0f / inv_mass_11;
    }
    float m_eff_9;
    if(_S2056)
    {
        m_eff_9 = m_imp_1;
    }
    else
    {
        m_eff_9 = m_imp_1 * m_body_2 / (m_imp_1 + m_body_2);
    }
    float modulus_2 = 1.0f / (1.0f / (float4(*((&kernelContext_242)->shots_0+(5U * shot_11 + 1U))) ).x + 1.0f / (float4(*((&kernelContext_242)->geometry_0+(3U * k_77 + 1U))) ).w);
    float _S2057 = max(speed_15, 0.00100000004749745f);
    float tau_9 = 2.86999988555908203f * pow(m_eff_9 * m_eff_9 / (_S2055 * modulus_2 * modulus_2 * _S2057), 0.20000000298023224f);
    float force_3 = m_eff_9 * speed_15 / tau_9;
    float3 contact_26 = _S2051.xyz + _S2052 * float3(t_in_10)  + d_35 * float3(_S2054) ;
    float delta_3 = pow(15.0f * m_eff_9 * _S2057 * _S2057 / (16.0f * modulus_2 * sqrt(_S2055)), 0.40000000596046448f);
    float a_h_0 = sqrt(_S2054 * delta_3);
    bool _S2058 = crushable_0(k_77, &kernelContext_242);
    float p_cap_0;
    if(_S2058)
    {
        p_cap_0 = (float4(*((&kernelContext_242)->crush_tab_0+2U * k_77)) ).x;
    }
    else
    {
        p_cap_0 = 0.0f;
    }
    float a_p_0;
    if(p_cap_0 > 0.0f)
    {
        a_p_0 = sqrt(force_3 / (3.14159274101257324f * p_cap_0));
    }
    else
    {
        a_p_0 = 0.0f;
    }
    float _S2059 = min(_S2054, max(a_h_0, a_p_0));
    float _S2060 = max(delta_3, _S2054 - sqrt(max(_S2054 * _S2054 - _S2059 * _S2059, 0.0f)));
    *((&kernelContext_242)->crush_rw_0+(bill_0 + 1U)) = packed_float4(float4(contact_26, _S2054)) ;
    *((&kernelContext_242)->crush_rw_0+(bill_0 + 2U)) = packed_float4(float4(d_35, _S2059)) ;
    *((&kernelContext_242)->crush_rw_0+_S2045) = packed_float4(float4(force_3, tau_9, _S2060, float(k_77 + 1U))) ;
    uint _S2061 = a_cover_0(&kernelContext_242);
    uint _S2062 = _S2061 + 128U * b_60;
    uint s_41 = 0U;
    for(;;)
    {
        if(s_41 < 64U)
        {
        }
        else
        {
            break;
        }
        uint _S2063 = _S2062 + 2U * s_41;
        atomic_store_explicit((&kernelContext_242)->atom_0+_S2063, 4294967295U, memory_order_relaxed);
        atomic_store_explicit((&kernelContext_242)->atom_0+(_S2063 + 1U), 4294967295U, memory_order_relaxed);
        s_41 = s_41 + 1U;
    }
    return;
}

bool cover_patch_0(uint k_78, uint thread* b_61, float4 thread* p1_0, float4 thread* p2_2, KernelContext_0 thread* kernelContext_243)
{
    uint _S2064 = body_of_0(k_78, kernelContext_243);
    *b_61 = _S2064;
    float4 _S2065 = float4(0.0f) ;
    *p1_0 = _S2065;
    *p2_2 = _S2065;
    thread uint shot_12;
    bool _S2066 = struck_0(*b_61, &shot_12, kernelContext_243);
    bool _S2067;
    if(!_S2066)
    {
        _S2067 = true;
    }
    else
    {
        uint _S2068 = crush_flags_0(k_78, kernelContext_243);
        _S2067 = (_S2068 & 1U) != 0U;
    }
    if(_S2067)
    {
        return false;
    }
    uint bill_1 = kernelContext_243->crush_0->r_bill_0 + 4U * *b_61;
    if(((float4(*(kernelContext_243->crush_rw_0+(bill_1 + 3U))) ).w) == 0.0f)
    {
        return false;
    }
    *p1_0 = float4(*(kernelContext_243->crush_rw_0+(bill_1 + 1U))) ;
    *p2_2 = float4(*(kernelContext_243->crush_rw_0+(bill_1 + 2U))) ;
    return true;
}

float3 cover_offset_0(uint s_42, float3 d_36, float a_16, float thread* rho_0)
{
    uint ring_2 = s_42 / 8U;
    uint sector_0 = s_42 % 8U;
    *rho_0 = a_16 * sqrt((float(ring_2) + 0.5f) / 8.0f);
    float theta_1 = 6.28318548202514648f * (float(sector_0) + 0.5f * float(ring_2 & 1U)) / 8.0f;
    float3 e_13;
    if((abs(d_36.x)) < 0.57735002040863037f)
    {
        e_13 = float3(1.0f, 0.0f, 0.0f);
    }
    else
    {
        if((abs(d_36.y)) < 0.57735002040863037f)
        {
            e_13 = float3(0.0f, 1.0f, 0.0f);
        }
        else
        {
            e_13 = float3(0.0f, 0.0f, 1.0f);
        }
    }
    float3 u_16 = normalize(cross(d_36, e_13));
    return float3(*rho_0)  * (float3(cos(theta_1))  * u_16 + float3(sin(theta_1))  * cross(d_36, u_16));
}

float cover_depth_0(uint k_79, uint s_43, float3 contact_27, float3 d_37, float a_17, float radius_4, KernelContext_0 thread* kernelContext_244)
{
    thread float rho_1;
    float _S2069 = 2.0f * radius_4;
    float3 _S2070 = contact_27 + cover_offset_0(s_43, d_37, a_17, &rho_1) - d_37 * float3(_S2069) ;
    thread Quat_0 q_37;
    float3 _S2071 = chunk_box_world_0(k_79, &q_37, kernelContext_244);
    uint _S2072 = 3U * k_79;
    Quat_0 _S2073 = quat_of_0(float4(*(kernelContext_244->geometry_0+(_S2072 + 2U))) );
    thread Quat_0 _S2074 = q_37;
    thread Quat_0 _S2075 = _S2073;
    Quat_0 _S2076 = quat_mul_0(&_S2074, &_S2075);
    thread Quat_0 _S2077 = _S2076;
    Quat_0 _S2078 = normalized_0(&_S2077);
    float3 _S2079 = (float4(*(kernelContext_244->geometry_0+(_S2072 + 1U))) ).xyz;
    float t0_3 = -1.00000001504746622e+30f;
    float t1_4 = 1.00000001504746622e+30f;
    uint ax_3 = 0U;
    for(;;)
    {
        if(ax_3 < 3U)
        {
        }
        else
        {
            break;
        }
        thread float3 e_14 = float3(0.0f) ;
        e_14[ax_3] = 1.0f;
        thread Quat_0 _S2080 = _S2078;
        float3 _S2081 = rotate_0(&_S2080, e_14);
        float o_14 = dot(_S2070 - _S2071, _S2081);
        float dv_3 = dot(d_37, _S2081);
        if((abs(dv_3)) < 9.99999971718068537e-10f)
        {
            if((abs(o_14)) > (_S2079[ax_3]))
            {
                return 1.00000001504746622e+30f;
            }
            ax_3 = ax_3 + 1U;
            continue;
        }
        float ta_4 = (- _S2079[ax_3] - o_14) / dv_3;
        float tb_4 = (_S2079[ax_3] - o_14) / dv_3;
        float _S2082 = min(t1_4, max(ta_4, tb_4));
        t0_3 = max(t0_3, min(ta_4, tb_4));
        t1_4 = _S2082;
        ax_3 = ax_3 + 1U;
    }
    bool _S2083;
    if(!(t0_3 <= t1_4))
    {
        _S2083 = true;
    }
    else
    {
        _S2083 = t1_4 < 0.0f;
    }
    if(_S2083)
    {
        return 1.00000001504746622e+30f;
    }
    return t0_3 - _S2069;
}

[[kernel]] void fr_strike_cover(uint3 id_86 [[thread_position_in_grid]], FractureParams_0 constant* params_93 [[buffer(0)]], atomic<uint> device* atom_93 [[buffer(5)]], uint device* work_93 [[buffer(4)]], uint device* sort_93 [[buffer(11)]], packed_float4 device* loads_93 [[buffer(12)]], packed_float4 device* frames_93 [[buffer(6)]], packed_float4 device* bodies_93 [[buffer(7)]], packed_float4 device* chunks_93 [[buffer(1)]], Record_natural_0 device* manifolds_93 [[buffer(10)]], packed_uint4 device* bonds_94 [[buffer(2)]], uint device* args_93 [[buffer(13)]], uint device* info_93 [[buffer(15)]], ScanParams_0 constant* scan_93 [[buffer(14)]], packed_float4 device* parts_93 [[buffer(3)]], packed_float4 device* colliders_93 [[buffer(8)]], packed_uint4 device* collider_info_93 [[buffer(9)]], packed_float4 device* view_chunks_93 [[buffer(17)]], ViewParams_0 constant* view_93 [[buffer(16)]], packed_float4 device* objects_93 [[buffer(18)]], uint device* shot_bodies_93 [[buffer(20)]], float device* lines_93 [[buffer(19)]], packed_float4 device* geometry_93 [[buffer(21)]], packed_float4 device* shots_93 [[buffer(22)]], packed_float4 device* lp_93 [[buffer(24)]], packed_float4 device* ext_96 [[buffer(23)]], packed_float4 device* engine_contacts_93 [[buffer(25)]], CrushParams_0 constant* crush_93 [[buffer(28)]], packed_float4 device* crush_rw_93 [[buffer(27)]], packed_float4 device* crush_tab_93 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_245;
    (&kernelContext_245)->params_0 = params_93;
    (&kernelContext_245)->atom_0 = atom_93;
    (&kernelContext_245)->work_0 = work_93;
    (&kernelContext_245)->sort_0 = sort_93;
    (&kernelContext_245)->loads_0 = loads_93;
    (&kernelContext_245)->frames_0 = frames_93;
    (&kernelContext_245)->bodies_0 = bodies_93;
    (&kernelContext_245)->chunks_0 = chunks_93;
    (&kernelContext_245)->manifolds_0 = manifolds_93;
    (&kernelContext_245)->bonds_0 = bonds_94;
    (&kernelContext_245)->args_0 = args_93;
    (&kernelContext_245)->info_0 = info_93;
    (&kernelContext_245)->scan_0 = scan_93;
    (&kernelContext_245)->parts_0 = parts_93;
    (&kernelContext_245)->colliders_0 = colliders_93;
    (&kernelContext_245)->collider_info_0 = collider_info_93;
    (&kernelContext_245)->view_chunks_0 = view_chunks_93;
    (&kernelContext_245)->view_0 = view_93;
    (&kernelContext_245)->objects_0 = objects_93;
    (&kernelContext_245)->shot_bodies_0 = shot_bodies_93;
    (&kernelContext_245)->lines_0 = lines_93;
    (&kernelContext_245)->geometry_0 = geometry_93;
    (&kernelContext_245)->shots_0 = shots_93;
    (&kernelContext_245)->lp_0 = lp_93;
    (&kernelContext_245)->ext_0 = ext_96;
    (&kernelContext_245)->engine_contacts_0 = engine_contacts_93;
    (&kernelContext_245)->crush_0 = crush_93;
    (&kernelContext_245)->crush_rw_0 = crush_rw_93;
    (&kernelContext_245)->crush_tab_0 = crush_tab_93;
    threadgroup array<uint, int(1024)> g_scan_93;
    (&kernelContext_245)->g_scan_0 = &g_scan_93;
    threadgroup array<float, int(64)> g_il_best_93;
    (&kernelContext_245)->g_il_best_0 = &g_il_best_93;
    threadgroup array<float, int(256)> g_gi_x_93;
    (&kernelContext_245)->g_gi_x_0 = &g_gi_x_93;
    threadgroup array<float, int(256)> g_gi_m_93;
    (&kernelContext_245)->g_gi_m_0 = &g_gi_m_93;
    threadgroup array<uint, int(1280)> g_gi_lo_93;
    (&kernelContext_245)->g_gi_lo_0 = &g_gi_lo_93;
    threadgroup array<uint, int(1280)> g_gi_hi_93;
    (&kernelContext_245)->g_gi_hi_0 = &g_gi_hi_93;
    uint k_80 = id_86.x;
    bool _S2084;
    if(k_80 >= (params_93->chunk_count_0))
    {
        _S2084 = true;
    }
    else
    {
        _S2084 = ((&kernelContext_245)->params_0->shot_count_0) == 0U;
    }
    if(_S2084)
    {
        _S2084 = true;
    }
    else
    {
        _S2084 = ((&kernelContext_245)->crush_0->enabled_0) == 0U;
    }
    if(_S2084)
    {
        return;
    }
    thread uint b_62;
    thread float4 p1_1;
    thread float4 p2_3;
    bool _S2085 = cover_patch_0(k_80, &b_62, &p1_1, &p2_3, &kernelContext_245);
    if(!_S2085)
    {
        return;
    }
    uint _S2086 = a_cover_0(&kernelContext_245);
    uint _S2087 = _S2086 + 128U * b_62;
    uint s_44 = 0U;
    for(;;)
    {
        if(s_44 < 64U)
        {
        }
        else
        {
            break;
        }
        float _S2088 = cover_depth_0(k_80, s_44, p1_1.xyz, p2_3.xyz, p2_3.w, p1_1.w, &kernelContext_245);
        if(_S2088 < 5.0000000752373311e+29f)
        {
            uint _S2089 = atomic_fetch_min_explicit((&kernelContext_245)->atom_0+(_S2087 + 2U * s_44), ordered_0(_S2088), memory_order_relaxed);
        }
        s_44 = s_44 + 1U;
    }
    return;
}

[[kernel]] void fr_strike_claim(uint3 id_87 [[thread_position_in_grid]], FractureParams_0 constant* params_94 [[buffer(0)]], atomic<uint> device* atom_94 [[buffer(5)]], uint device* work_94 [[buffer(4)]], uint device* sort_94 [[buffer(11)]], packed_float4 device* loads_94 [[buffer(12)]], packed_float4 device* frames_94 [[buffer(6)]], packed_float4 device* bodies_94 [[buffer(7)]], packed_float4 device* chunks_94 [[buffer(1)]], Record_natural_0 device* manifolds_94 [[buffer(10)]], packed_uint4 device* bonds_95 [[buffer(2)]], uint device* args_94 [[buffer(13)]], uint device* info_94 [[buffer(15)]], ScanParams_0 constant* scan_94 [[buffer(14)]], packed_float4 device* parts_94 [[buffer(3)]], packed_float4 device* colliders_94 [[buffer(8)]], packed_uint4 device* collider_info_94 [[buffer(9)]], packed_float4 device* view_chunks_94 [[buffer(17)]], ViewParams_0 constant* view_94 [[buffer(16)]], packed_float4 device* objects_94 [[buffer(18)]], uint device* shot_bodies_94 [[buffer(20)]], float device* lines_94 [[buffer(19)]], packed_float4 device* geometry_94 [[buffer(21)]], packed_float4 device* shots_94 [[buffer(22)]], packed_float4 device* lp_94 [[buffer(24)]], packed_float4 device* ext_97 [[buffer(23)]], packed_float4 device* engine_contacts_94 [[buffer(25)]], CrushParams_0 constant* crush_94 [[buffer(28)]], packed_float4 device* crush_rw_94 [[buffer(27)]], packed_float4 device* crush_tab_94 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_246;
    (&kernelContext_246)->params_0 = params_94;
    (&kernelContext_246)->atom_0 = atom_94;
    (&kernelContext_246)->work_0 = work_94;
    (&kernelContext_246)->sort_0 = sort_94;
    (&kernelContext_246)->loads_0 = loads_94;
    (&kernelContext_246)->frames_0 = frames_94;
    (&kernelContext_246)->bodies_0 = bodies_94;
    (&kernelContext_246)->chunks_0 = chunks_94;
    (&kernelContext_246)->manifolds_0 = manifolds_94;
    (&kernelContext_246)->bonds_0 = bonds_95;
    (&kernelContext_246)->args_0 = args_94;
    (&kernelContext_246)->info_0 = info_94;
    (&kernelContext_246)->scan_0 = scan_94;
    (&kernelContext_246)->parts_0 = parts_94;
    (&kernelContext_246)->colliders_0 = colliders_94;
    (&kernelContext_246)->collider_info_0 = collider_info_94;
    (&kernelContext_246)->view_chunks_0 = view_chunks_94;
    (&kernelContext_246)->view_0 = view_94;
    (&kernelContext_246)->objects_0 = objects_94;
    (&kernelContext_246)->shot_bodies_0 = shot_bodies_94;
    (&kernelContext_246)->lines_0 = lines_94;
    (&kernelContext_246)->geometry_0 = geometry_94;
    (&kernelContext_246)->shots_0 = shots_94;
    (&kernelContext_246)->lp_0 = lp_94;
    (&kernelContext_246)->ext_0 = ext_97;
    (&kernelContext_246)->engine_contacts_0 = engine_contacts_94;
    (&kernelContext_246)->crush_0 = crush_94;
    (&kernelContext_246)->crush_rw_0 = crush_rw_94;
    (&kernelContext_246)->crush_tab_0 = crush_tab_94;
    threadgroup array<uint, int(1024)> g_scan_94;
    (&kernelContext_246)->g_scan_0 = &g_scan_94;
    threadgroup array<float, int(64)> g_il_best_94;
    (&kernelContext_246)->g_il_best_0 = &g_il_best_94;
    threadgroup array<float, int(256)> g_gi_x_94;
    (&kernelContext_246)->g_gi_x_0 = &g_gi_x_94;
    threadgroup array<float, int(256)> g_gi_m_94;
    (&kernelContext_246)->g_gi_m_0 = &g_gi_m_94;
    threadgroup array<uint, int(1280)> g_gi_lo_94;
    (&kernelContext_246)->g_gi_lo_0 = &g_gi_lo_94;
    threadgroup array<uint, int(1280)> g_gi_hi_94;
    (&kernelContext_246)->g_gi_hi_0 = &g_gi_hi_94;
    uint k_81 = id_87.x;
    bool _S2090;
    if(k_81 >= (params_94->chunk_count_0))
    {
        _S2090 = true;
    }
    else
    {
        _S2090 = ((&kernelContext_246)->params_0->shot_count_0) == 0U;
    }
    if(_S2090)
    {
        _S2090 = true;
    }
    else
    {
        _S2090 = ((&kernelContext_246)->crush_0->enabled_0) == 0U;
    }
    if(_S2090)
    {
        return;
    }
    thread uint b_63;
    thread float4 p1_2;
    thread float4 p2_4;
    bool _S2091 = cover_patch_0(k_81, &b_63, &p1_2, &p2_4, &kernelContext_246);
    if(!_S2091)
    {
        return;
    }
    uint _S2092 = a_cover_0(&kernelContext_246);
    uint _S2093 = _S2092 + 128U * b_63;
    uint s_45 = 0U;
    for(;;)
    {
        if(s_45 < 64U)
        {
        }
        else
        {
            break;
        }
        uint _S2094 = _S2093 + 2U * s_45;
        uint first_4 = atomic_load_explicit((&kernelContext_246)->atom_0+_S2094, memory_order_relaxed);
        if(first_4 == 4294967295U)
        {
            s_45 = s_45 + 1U;
            continue;
        }
        float _S2095 = cover_depth_0(k_81, s_45, p1_2.xyz, p2_4.xyz, p2_4.w, p1_2.w, &kernelContext_246);
        if(_S2095 < 5.0000000752373311e+29f)
        {
            _S2090 = _S2095 <= (unordered_0(first_4) + 0.00009999999747379f);
        }
        else
        {
            _S2090 = false;
        }
        if(_S2090)
        {
            uint _S2096 = atomic_fetch_min_explicit((&kernelContext_246)->atom_0+(_S2094 + 1U), k_81, memory_order_relaxed);
        }
        s_45 = s_45 + 1U;
    }
    return;
}

bool same_body_0(uint j_22, uint k_82, KernelContext_0 thread* kernelContext_247)
{
    return (as_type<uint>(((float4(*(kernelContext_247->shots_0+5U * j_22)) ).x))) == (as_type<uint>(((float4(*(kernelContext_247->shots_0+5U * k_82)) ).x)));
}

bool same_body_1(uint j_23, uint k_83, KernelContext_0 thread* kernelContext_248)
{
    return (as_type<uint>(((float4(*(kernelContext_248->shots_0+5U * j_23)) ).x))) == (as_type<uint>(((float4(*(kernelContext_248->shots_0+5U * k_83)) ).x)));
}

uint lead_of_0(uint k_84, KernelContext_0 thread* kernelContext_249)
{
    uint j_24 = 0U;
    for(;;)
    {
        if(j_24 < k_84)
        {
        }
        else
        {
            break;
        }
        bool _S2097 = same_body_1(j_24, k_84, kernelContext_249);
        if(_S2097)
        {
            return j_24;
        }
        j_24 = j_24 + 1U;
    }
    return k_84;
}

uint lead_of_1(uint k_85, KernelContext_0 thread* kernelContext_250)
{
    uint j_25 = 0U;
    for(;;)
    {
        if(j_25 < k_85)
        {
        }
        else
        {
            break;
        }
        bool _S2098 = same_body_1(j_25, k_85, kernelContext_250);
        if(_S2098)
        {
            return j_25;
        }
        j_25 = j_25 + 1U;
    }
    return k_85;
}

bool lead_shot_0(uint k_86, KernelContext_0 thread* kernelContext_251)
{
    uint _S2099 = lead_of_1(k_86, kernelContext_251);
    return _S2099 == k_86;
}

float strike_load_0(uint k_87, uint slot_8, float3 f_19, float3 at_26, float tau_10, float budget_0, KernelContext_0 thread* kernelContext_252)
{
    bool _S2100 = crushable_0(k_87, kernelContext_252);
    bool _S2101;
    if(!_S2100)
    {
        _S2101 = true;
    }
    else
    {
        uint _S2102 = crush_flags_0(k_87, kernelContext_252);
        _S2101 = (_S2102 & 1U) != 0U;
    }
    if(_S2101)
    {
        _S2101 = true;
    }
    else
    {
        _S2101 = !(budget_0 > 0.0f);
    }
    if(_S2101)
    {
        return 0.0f;
    }
    thread Quat_0 q_38;
    thread float3 origin_13;
    structure_pose_0(slot_8, 7U * slot_8, &q_38, &origin_13, kernelContext_252);
    float3 _S2103 = (float4(*(kernelContext_252->chunks_0+4U * k_87)) ).xyz;
    thread Quat_0 _S2104 = q_38;
    float3 _S2105 = rotate_0(&_S2104, _S2103);
    float3 centre_5 = origin_13 + _S2105;
    thread Quat_0 _S2106 = q_38;
    float4 _S2107 = bond_centroid_0(k_87, &_S2106, origin_13, centre_5, kernelContext_252);
    if(!((_S2107.w) > 0.0f))
    {
        return 0.0f;
    }
    Sym_0 _S2108 = sym_outer_0(_S2107.xyz, - f_19);
    thread Sym_0 _S2109 = sym_outer_0(at_26 - centre_5, f_19);
    thread Sym_0 _S2110 = _S2108;
    Sym_0 _S2111 = sym_add_0(&_S2109, &_S2110);
    float before_0 = (float4(*(kernelContext_252->crush_rw_0+k_87)) ).x;
    float _S2112 = min(tau_10, kernelContext_252->params_0->dt_0);
    thread Sym_0 _S2113 = _S2111;
    thread Sym_0 _S2114 = _S2111;
    float4 _S2115 = crush_two_0(&_S2113, _S2112, &_S2114, 0.0f, k_87, before_0, kernelContext_252);
    uint _S2116 = 2U * k_87;
    float per_0 = (float4(*(kernelContext_252->crush_tab_0+_S2116)) ).w * (float4(*(kernelContext_252->crush_tab_0+(_S2116 + 1U))) ).y;
    float energy_2 = (_S2115.x - before_0) * per_0;
    float energy_3;
    float4 step_9;
    if(energy_2 > budget_0)
    {
        float d_38 = before_0 + budget_0 / per_0;
        float _S2117 = min(d_38, 1.0f);
        float _S2118 = _S2115.y;
        float _S2119 = _S2115.z;
        if(d_38 >= 1.0f)
        {
            energy_3 = 1.0f;
        }
        else
        {
            energy_3 = 0.0f;
        }
        step_9 = float4(_S2117, _S2118, _S2119, energy_3);
        energy_3 = budget_0;
    }
    else
    {
        step_9 = _S2115;
        energy_3 = energy_2;
    }
    crush_record_0(k_87, step_9, 2U, kernelContext_252);
    return energy_3;
}

bool cell_in_0(uint2 mask_0, uint c_28)
{
    return (((mask_0[c_28 / 32U]) >> (c_28 % 32U)) & 1U) != 0U;
}

float strike_crush_body_0(uint b_64, uint s_46, float budget_1, KernelContext_0 thread* kernelContext_253)
{
    uint total_1;
    bool _S2120;
    uint bill_2 = kernelContext_253->crush_0->r_bill_0 + 4U * b_64;
    uint _S2121 = bill_2 + 1U;
    float4 _S2122 = float4(*(kernelContext_253->crush_rw_0+_S2121)) ;
    float4 _S2123 = float4(*(kernelContext_253->crush_rw_0+(bill_2 + 2U))) ;
    float4 _S2124 = float4(*(kernelContext_253->crush_rw_0+(bill_2 + 3U))) ;
    float3 contact_28 = _S2122.xyz;
    float3 d_39 = _S2123.xyz;
    float _S2125 = _S2123.w;
    float _S2126 = _S2122.w;
    uint _S2127 = a_cover_0(kernelContext_253);
    uint _S2128 = _S2127 + 128U * b_64;
    float first_5 = 1.00000001504746622e+30f;
    uint c_29 = 0U;
    for(;;)
    {
        if(c_29 < 64U)
        {
        }
        else
        {
            break;
        }
        uint _S2129 = _S2128 + 2U * c_29;
        uint _S2130 = atomic_load_explicit(kernelContext_253->atom_0+(_S2129 + 1U), memory_order_relaxed);
        if(_S2130 == 4294967295U)
        {
            c_29 = c_29 + 1U;
            continue;
        }
        thread float rho_2;
        float3 _S2131 = cover_offset_0(c_29, d_39, _S2125, &rho_2);
        uint _S2132 = atomic_load_explicit(kernelContext_253->atom_0+_S2129, memory_order_relaxed);
        first_5 = min(first_5, unordered_0(_S2132) + _S2126 - sqrt(max(_S2126 * _S2126 - rho_2 * rho_2, 0.0f)));
        c_29 = c_29 + 1U;
    }
    thread uint2 counted_0 = uint2(0U) ;
    c_29 = 0U;
    uint total_2 = 0U;
    for(;;)
    {
        if(c_29 < 64U)
        {
        }
        else
        {
            break;
        }
        uint _S2133 = _S2128 + 2U * c_29;
        uint _S2134 = atomic_load_explicit(kernelContext_253->atom_0+(_S2133 + 1U), memory_order_relaxed);
        if(_S2134 == 4294967295U)
        {
            c_29 = c_29 + 1U;
            continue;
        }
        thread float rho_3;
        float3 _S2135 = cover_offset_0(c_29, d_39, _S2125, &rho_3);
        uint _S2136 = atomic_load_explicit(kernelContext_253->atom_0+_S2133, memory_order_relaxed);
        if((unordered_0(_S2136) + _S2126 - sqrt(max(_S2126 * _S2126 - rho_3 * rho_3, 0.0f)) - first_5) <= (_S2124.z))
        {
            counted_0[c_29 / 32U] = (counted_0[c_29 / 32U]) | (1U << (c_29 % 32U));
            total_1 = total_2 + 1U;
        }
        else
        {
            total_1 = total_2;
        }
        total_2 = total_1;
        c_29 = c_29 + 1U;
    }
    float3 _S2137 = float3(0.0f) ;
    float energy_4;
    float3 point_1;
    if(total_2 == 0U)
    {
        float _S2138 = strike_load_0(uint(_S2124.w) - 1U, b_64, d_39 * float3(_S2124.x) , contact_28, _S2124.y, budget_1, kernelContext_253);
        float3 _S2139 = float3(_S2138)  * contact_28;
        energy_4 = _S2138;
        point_1 = _S2139;
    }
    else
    {
        energy_4 = 0.0f;
        point_1 = _S2137;
    }
    c_29 = 0U;
    for(;;)
    {
        if(c_29 < 64U)
        {
        }
        else
        {
            break;
        }
        if(!cell_in_0(counted_0, c_29))
        {
            c_29 = c_29 + 1U;
            continue;
        }
        uint k_88 = atomic_load_explicit(kernelContext_253->atom_0+(_S2128 + 2U * c_29 + 1U), memory_order_relaxed);
        bool seen_0 = false;
        total_1 = 0U;
        for(;;)
        {
            if(total_1 < c_29)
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
                    uint _S2140 = atomic_load_explicit(kernelContext_253->atom_0+(_S2128 + 2U * total_1 + 1U), memory_order_relaxed);
                    _S2120 = _S2140 == k_88;
                }
                else
                {
                    _S2120 = false;
                }
                seen_0 = _S2120;
            }
            total_1 = total_1 + 1U;
        }
        if(seen_0)
        {
            c_29 = c_29 + 1U;
            continue;
        }
        uint e_15 = c_29;
        float3 at_27 = _S2137;
        uint n_8 = 0U;
        for(;;)
        {
            if(e_15 < 64U)
            {
            }
            else
            {
                break;
            }
            if(!cell_in_0(counted_0, e_15))
            {
                _S2120 = true;
            }
            else
            {
                uint _S2141 = atomic_load_explicit(kernelContext_253->atom_0+(_S2128 + 2U * e_15 + 1U), memory_order_relaxed);
                _S2120 = _S2141 != k_88;
            }
            if(_S2120)
            {
                e_15 = e_15 + 1U;
                continue;
            }
            thread float rho_4;
            float3 _S2142 = contact_28 + cover_offset_0(e_15, d_39, _S2125, &rho_4);
            uint _S2143 = atomic_load_explicit(kernelContext_253->atom_0+(_S2128 + 2U * e_15), memory_order_relaxed);
            uint _S2144 = n_8 + 1U;
            at_27 = at_27 + (_S2142 + d_39 * float3(unordered_0(_S2143)) );
            n_8 = _S2144;
            e_15 = e_15 + 1U;
        }
        float _S2145 = float(n_8);
        float3 at_28 = at_27 / float3(_S2145) ;
        float _S2146 = strike_load_0(k_88, b_64, d_39 * float3((_S2124.x * _S2145 / float(total_2))) , at_28, _S2124.y, budget_1 - energy_4, kernelContext_253);
        float3 point_2 = point_1 + float3(_S2146)  * at_28;
        energy_4 = energy_4 + _S2146;
        point_1 = point_2;
        c_29 = c_29 + 1U;
    }
    *(kernelContext_253->crush_rw_0+bill_2) = packed_float4(float4(energy_4, float(s_46 + 1U), 0.0f, 0.0f)) ;
    if(energy_4 > 0.0f)
    {
        *(kernelContext_253->crush_rw_0+_S2121) = packed_float4(float4(point_1 / float3(energy_4) , 0.0f)) ;
    }
    return energy_4;
}

[[kernel]] void fr_strike_crush(uint3 id_88 [[thread_position_in_grid]], FractureParams_0 constant* params_95 [[buffer(0)]], atomic<uint> device* atom_95 [[buffer(5)]], uint device* work_95 [[buffer(4)]], uint device* sort_95 [[buffer(11)]], packed_float4 device* loads_95 [[buffer(12)]], packed_float4 device* frames_95 [[buffer(6)]], packed_float4 device* bodies_95 [[buffer(7)]], packed_float4 device* chunks_95 [[buffer(1)]], Record_natural_0 device* manifolds_95 [[buffer(10)]], packed_uint4 device* bonds_96 [[buffer(2)]], uint device* args_95 [[buffer(13)]], uint device* info_95 [[buffer(15)]], ScanParams_0 constant* scan_95 [[buffer(14)]], packed_float4 device* parts_95 [[buffer(3)]], packed_float4 device* colliders_95 [[buffer(8)]], packed_uint4 device* collider_info_95 [[buffer(9)]], packed_float4 device* view_chunks_95 [[buffer(17)]], ViewParams_0 constant* view_95 [[buffer(16)]], packed_float4 device* objects_95 [[buffer(18)]], uint device* shot_bodies_95 [[buffer(20)]], float device* lines_95 [[buffer(19)]], packed_float4 device* geometry_95 [[buffer(21)]], packed_float4 device* shots_95 [[buffer(22)]], packed_float4 device* lp_95 [[buffer(24)]], packed_float4 device* ext_98 [[buffer(23)]], packed_float4 device* engine_contacts_95 [[buffer(25)]], CrushParams_0 constant* crush_95 [[buffer(28)]], packed_float4 device* crush_rw_95 [[buffer(27)]], packed_float4 device* crush_tab_95 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_254;
    (&kernelContext_254)->params_0 = params_95;
    (&kernelContext_254)->atom_0 = atom_95;
    (&kernelContext_254)->work_0 = work_95;
    (&kernelContext_254)->sort_0 = sort_95;
    (&kernelContext_254)->loads_0 = loads_95;
    (&kernelContext_254)->frames_0 = frames_95;
    (&kernelContext_254)->bodies_0 = bodies_95;
    (&kernelContext_254)->chunks_0 = chunks_95;
    (&kernelContext_254)->manifolds_0 = manifolds_95;
    (&kernelContext_254)->bonds_0 = bonds_96;
    (&kernelContext_254)->args_0 = args_95;
    (&kernelContext_254)->info_0 = info_95;
    (&kernelContext_254)->scan_0 = scan_95;
    (&kernelContext_254)->parts_0 = parts_95;
    (&kernelContext_254)->colliders_0 = colliders_95;
    (&kernelContext_254)->collider_info_0 = collider_info_95;
    (&kernelContext_254)->view_chunks_0 = view_chunks_95;
    (&kernelContext_254)->view_0 = view_95;
    (&kernelContext_254)->objects_0 = objects_95;
    (&kernelContext_254)->shot_bodies_0 = shot_bodies_95;
    (&kernelContext_254)->lines_0 = lines_95;
    (&kernelContext_254)->geometry_0 = geometry_95;
    (&kernelContext_254)->shots_0 = shots_95;
    (&kernelContext_254)->lp_0 = lp_95;
    (&kernelContext_254)->ext_0 = ext_98;
    (&kernelContext_254)->engine_contacts_0 = engine_contacts_95;
    (&kernelContext_254)->crush_0 = crush_95;
    (&kernelContext_254)->crush_rw_0 = crush_rw_95;
    (&kernelContext_254)->crush_tab_0 = crush_tab_95;
    threadgroup array<uint, int(1024)> g_scan_95;
    (&kernelContext_254)->g_scan_0 = &g_scan_95;
    threadgroup array<float, int(64)> g_il_best_95;
    (&kernelContext_254)->g_il_best_0 = &g_il_best_95;
    threadgroup array<float, int(256)> g_gi_x_95;
    (&kernelContext_254)->g_gi_x_0 = &g_gi_x_95;
    threadgroup array<float, int(256)> g_gi_m_95;
    (&kernelContext_254)->g_gi_m_0 = &g_gi_m_95;
    threadgroup array<uint, int(1280)> g_gi_lo_95;
    (&kernelContext_254)->g_gi_lo_0 = &g_gi_lo_95;
    threadgroup array<uint, int(1280)> g_gi_hi_95;
    (&kernelContext_254)->g_gi_hi_0 = &g_gi_hi_95;
    uint s_47 = id_88.x;
    bool _S2147;
    if(s_47 >= (params_95->shot_count_0))
    {
        _S2147 = true;
    }
    else
    {
        _S2147 = ((&kernelContext_254)->crush_0->enabled_0) == 0U;
    }
    if(_S2147)
    {
        _S2147 = true;
    }
    else
    {
        bool _S2148 = lead_shot_0(s_47, &kernelContext_254);
        _S2147 = !_S2148;
    }
    if(_S2147)
    {
        return;
    }
    uint sb_5 = 7U * (as_type<uint>(((float4(*((&kernelContext_254)->shots_0+5U * s_47)) ).x)));
    float inv_mass_12 = (float4(*((&kernelContext_254)->bodies_0+sb_5)) ).w;
    float3 v_20 = (float4(*((&kernelContext_254)->bodies_0+(sb_5 + 3U))) ).xyz;
    float budget_2;
    if(inv_mass_12 > 0.0f)
    {
        budget_2 = 0.5f * dot(v_20, v_20) / inv_mass_12;
    }
    else
    {
        budget_2 = 1.00000001504746622e+30f;
    }
    uint b_65 = 0U;
    for(;;)
    {
        if(b_65 < ((&kernelContext_254)->params_0->body_count_0))
        {
        }
        else
        {
            break;
        }
        thread uint shot_13;
        bool _S2149 = struck_0(b_65, &shot_13, &kernelContext_254);
        if(!_S2149)
        {
            _S2147 = true;
        }
        else
        {
            bool _S2150 = same_body_0(shot_13, s_47, &kernelContext_254);
            _S2147 = !_S2150;
        }
        bool _S2151;
        if(_S2147)
        {
            _S2151 = true;
        }
        else
        {
            _S2151 = ((float4(*((&kernelContext_254)->crush_rw_0+((&kernelContext_254)->crush_0->r_bill_0 + 4U * b_65 + 3U))) ).w) == 0.0f;
        }
        if(_S2151)
        {
            b_65 = b_65 + 1U;
            continue;
        }
        float _S2152 = strike_crush_body_0(b_65, shot_13, budget_2, &kernelContext_254);
        budget_2 = budget_2 - _S2152;
        b_65 = b_65 + 1U;
    }
    return;
}

[[kernel]] void fr_crush_bill(uint3 id_89 [[thread_position_in_grid]], FractureParams_0 constant* params_96 [[buffer(0)]], atomic<uint> device* atom_96 [[buffer(5)]], uint device* work_96 [[buffer(4)]], uint device* sort_96 [[buffer(11)]], packed_float4 device* loads_96 [[buffer(12)]], packed_float4 device* frames_96 [[buffer(6)]], packed_float4 device* bodies_96 [[buffer(7)]], packed_float4 device* chunks_96 [[buffer(1)]], Record_natural_0 device* manifolds_96 [[buffer(10)]], packed_uint4 device* bonds_97 [[buffer(2)]], uint device* args_96 [[buffer(13)]], uint device* info_96 [[buffer(15)]], ScanParams_0 constant* scan_96 [[buffer(14)]], packed_float4 device* parts_96 [[buffer(3)]], packed_float4 device* colliders_96 [[buffer(8)]], packed_uint4 device* collider_info_96 [[buffer(9)]], packed_float4 device* view_chunks_96 [[buffer(17)]], ViewParams_0 constant* view_96 [[buffer(16)]], packed_float4 device* objects_96 [[buffer(18)]], uint device* shot_bodies_96 [[buffer(20)]], float device* lines_96 [[buffer(19)]], packed_float4 device* geometry_96 [[buffer(21)]], packed_float4 device* shots_96 [[buffer(22)]], packed_float4 device* lp_96 [[buffer(24)]], packed_float4 device* ext_99 [[buffer(23)]], packed_float4 device* engine_contacts_96 [[buffer(25)]], CrushParams_0 constant* crush_96 [[buffer(28)]], packed_float4 device* crush_rw_96 [[buffer(27)]], packed_float4 device* crush_tab_96 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_255;
    (&kernelContext_255)->params_0 = params_96;
    (&kernelContext_255)->atom_0 = atom_96;
    (&kernelContext_255)->work_0 = work_96;
    (&kernelContext_255)->sort_0 = sort_96;
    (&kernelContext_255)->loads_0 = loads_96;
    (&kernelContext_255)->frames_0 = frames_96;
    (&kernelContext_255)->bodies_0 = bodies_96;
    (&kernelContext_255)->chunks_0 = chunks_96;
    (&kernelContext_255)->manifolds_0 = manifolds_96;
    (&kernelContext_255)->bonds_0 = bonds_97;
    (&kernelContext_255)->args_0 = args_96;
    (&kernelContext_255)->info_0 = info_96;
    (&kernelContext_255)->scan_0 = scan_96;
    (&kernelContext_255)->parts_0 = parts_96;
    (&kernelContext_255)->colliders_0 = colliders_96;
    (&kernelContext_255)->collider_info_0 = collider_info_96;
    (&kernelContext_255)->view_chunks_0 = view_chunks_96;
    (&kernelContext_255)->view_0 = view_96;
    (&kernelContext_255)->objects_0 = objects_96;
    (&kernelContext_255)->shot_bodies_0 = shot_bodies_96;
    (&kernelContext_255)->lines_0 = lines_96;
    (&kernelContext_255)->geometry_0 = geometry_96;
    (&kernelContext_255)->shots_0 = shots_96;
    (&kernelContext_255)->lp_0 = lp_96;
    (&kernelContext_255)->ext_0 = ext_99;
    (&kernelContext_255)->engine_contacts_0 = engine_contacts_96;
    (&kernelContext_255)->crush_0 = crush_96;
    (&kernelContext_255)->crush_rw_0 = crush_rw_96;
    (&kernelContext_255)->crush_tab_0 = crush_tab_96;
    threadgroup array<uint, int(1024)> g_scan_96;
    (&kernelContext_255)->g_scan_0 = &g_scan_96;
    threadgroup array<float, int(64)> g_il_best_96;
    (&kernelContext_255)->g_il_best_0 = &g_il_best_96;
    threadgroup array<float, int(256)> g_gi_x_96;
    (&kernelContext_255)->g_gi_x_0 = &g_gi_x_96;
    threadgroup array<float, int(256)> g_gi_m_96;
    (&kernelContext_255)->g_gi_m_0 = &g_gi_m_96;
    threadgroup array<uint, int(1280)> g_gi_lo_96;
    (&kernelContext_255)->g_gi_lo_0 = &g_gi_lo_96;
    threadgroup array<uint, int(1280)> g_gi_hi_96;
    (&kernelContext_255)->g_gi_hi_0 = &g_gi_hi_96;
    uint s_48 = id_89.x;
    bool _S2153;
    if(s_48 >= (params_96->shot_count_0))
    {
        _S2153 = true;
    }
    else
    {
        _S2153 = ((&kernelContext_255)->crush_0->enabled_0) == 0U;
    }
    if(_S2153)
    {
        return;
    }
    *((&kernelContext_255)->crush_rw_0+((&kernelContext_255)->crush_0->r_shot_0 + s_48)) = packed_float4(float4(0.0f) ) ;
    bool _S2154 = lead_shot_0(s_48, &kernelContext_255);
    if(!_S2154)
    {
        return;
    }
    uint b_66 = 0U;
    float energy_5 = 0.0f;
    for(;;)
    {
        if(b_66 < ((&kernelContext_255)->params_0->body_count_0))
        {
        }
        else
        {
            break;
        }
        float4 _S2155 = float4(*((&kernelContext_255)->crush_rw_0+((&kernelContext_255)->crush_0->r_bill_0 + 4U * b_66))) ;
        float _S2156 = _S2155.y;
        if(_S2156 > 0.0f)
        {
            bool _S2157 = same_body_0(uint(_S2156) - 1U, s_48, &kernelContext_255);
            _S2153 = _S2157;
        }
        else
        {
            _S2153 = false;
        }
        if(_S2153)
        {
            energy_5 = energy_5 + _S2155.x;
        }
        b_66 = b_66 + 1U;
    }
    if(!(energy_5 > 0.0f))
    {
        return;
    }
    uint sb_6 = 7U * (as_type<uint>(((float4(*((&kernelContext_255)->shots_0+5U * s_48)) ).x)));
    float inv_mass_13 = (float4(*((&kernelContext_255)->bodies_0+sb_6)) ).w;
    if(!(inv_mass_13 > 0.0f))
    {
        return;
    }
    float m_10 = 1.0f / inv_mass_13;
    float3 v_21 = (float4(*((&kernelContext_255)->bodies_0+(sb_6 + 3U))) ).xyz;
    float speed_16 = length(v_21);
    float j_26 = m_10 * (speed_16 - sqrt(max(speed_16 * speed_16 - 2.0f * energy_5 / m_10, 0.0f)));
    bool _S2158 = speed_16 > 0.0f;
    float3 _S2159;
    if(_S2158)
    {
        _S2159 = - v_21 * float3((j_26 / (m_10 * speed_16))) ;
    }
    else
    {
        _S2159 = float3(0.0f) ;
    }
    uint region_8 = 0U;
    for(;;)
    {
        if(region_8 < 2U)
        {
        }
        else
        {
            break;
        }
        uint w_14 = sb_6 + region_8 * 7U * (&kernelContext_255)->params_0->max_bodies_0 + 3U;
        *((&kernelContext_255)->bodies_0+w_14) = packed_float4(float4((float4(*((&kernelContext_255)->bodies_0+w_14)) ).xyz + _S2159, (float4(*((&kernelContext_255)->bodies_0+w_14)) ).w)) ;
        region_8 = region_8 + 1U;
    }
    packed_float4 device* _S2160 = (&kernelContext_255)->crush_rw_0+((&kernelContext_255)->crush_0->r_shot_0 + s_48);
    if(_S2158)
    {
        _S2159 = v_21 * float3((j_26 / speed_16)) ;
    }
    else
    {
        _S2159 = float3(0.0f) ;
    }
    *_S2160 = packed_float4(float4(_S2159, energy_5)) ;
    return;
}

float3 inverse_rotate_0(const Quat_0 thread* q_39, float3 v_22)
{
    thread Quat_0 c_30;
    (&c_30)->w_0 = q_39->w_0;
    (&c_30)->x_0 = - q_39->x_0;
    (&c_30)->y_0 = - q_39->y_0;
    (&c_30)->z_0 = - q_39->z_0;
    thread Quat_0 _S2161 = c_30;
    float3 _S2162 = rotate_0(&_S2161, v_22);
    return _S2162;
}

[[kernel]] void fr_crush_push(uint3 id_90 [[thread_position_in_grid]], FractureParams_0 constant* params_97 [[buffer(0)]], atomic<uint> device* atom_97 [[buffer(5)]], uint device* work_97 [[buffer(4)]], uint device* sort_97 [[buffer(11)]], packed_float4 device* loads_97 [[buffer(12)]], packed_float4 device* frames_97 [[buffer(6)]], packed_float4 device* bodies_97 [[buffer(7)]], packed_float4 device* chunks_97 [[buffer(1)]], Record_natural_0 device* manifolds_97 [[buffer(10)]], packed_uint4 device* bonds_98 [[buffer(2)]], uint device* args_97 [[buffer(13)]], uint device* info_97 [[buffer(15)]], ScanParams_0 constant* scan_97 [[buffer(14)]], packed_float4 device* parts_97 [[buffer(3)]], packed_float4 device* colliders_97 [[buffer(8)]], packed_uint4 device* collider_info_97 [[buffer(9)]], packed_float4 device* view_chunks_97 [[buffer(17)]], ViewParams_0 constant* view_97 [[buffer(16)]], packed_float4 device* objects_97 [[buffer(18)]], uint device* shot_bodies_97 [[buffer(20)]], float device* lines_97 [[buffer(19)]], packed_float4 device* geometry_97 [[buffer(21)]], packed_float4 device* shots_97 [[buffer(22)]], packed_float4 device* lp_97 [[buffer(24)]], packed_float4 device* ext_100 [[buffer(23)]], packed_float4 device* engine_contacts_97 [[buffer(25)]], CrushParams_0 constant* crush_97 [[buffer(28)]], packed_float4 device* crush_rw_97 [[buffer(27)]], packed_float4 device* crush_tab_97 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_256;
    (&kernelContext_256)->params_0 = params_97;
    (&kernelContext_256)->atom_0 = atom_97;
    (&kernelContext_256)->work_0 = work_97;
    (&kernelContext_256)->sort_0 = sort_97;
    (&kernelContext_256)->loads_0 = loads_97;
    (&kernelContext_256)->frames_0 = frames_97;
    (&kernelContext_256)->bodies_0 = bodies_97;
    (&kernelContext_256)->chunks_0 = chunks_97;
    (&kernelContext_256)->manifolds_0 = manifolds_97;
    (&kernelContext_256)->bonds_0 = bonds_98;
    (&kernelContext_256)->args_0 = args_97;
    (&kernelContext_256)->info_0 = info_97;
    (&kernelContext_256)->scan_0 = scan_97;
    (&kernelContext_256)->parts_0 = parts_97;
    (&kernelContext_256)->colliders_0 = colliders_97;
    (&kernelContext_256)->collider_info_0 = collider_info_97;
    (&kernelContext_256)->view_chunks_0 = view_chunks_97;
    (&kernelContext_256)->view_0 = view_97;
    (&kernelContext_256)->objects_0 = objects_97;
    (&kernelContext_256)->shot_bodies_0 = shot_bodies_97;
    (&kernelContext_256)->lines_0 = lines_97;
    (&kernelContext_256)->geometry_0 = geometry_97;
    (&kernelContext_256)->shots_0 = shots_97;
    (&kernelContext_256)->lp_0 = lp_97;
    (&kernelContext_256)->ext_0 = ext_100;
    (&kernelContext_256)->engine_contacts_0 = engine_contacts_97;
    (&kernelContext_256)->crush_0 = crush_97;
    (&kernelContext_256)->crush_rw_0 = crush_rw_97;
    (&kernelContext_256)->crush_tab_0 = crush_tab_97;
    threadgroup array<uint, int(1024)> g_scan_97;
    (&kernelContext_256)->g_scan_0 = &g_scan_97;
    threadgroup array<float, int(64)> g_il_best_97;
    (&kernelContext_256)->g_il_best_0 = &g_il_best_97;
    threadgroup array<float, int(256)> g_gi_x_97;
    (&kernelContext_256)->g_gi_x_0 = &g_gi_x_97;
    threadgroup array<float, int(256)> g_gi_m_97;
    (&kernelContext_256)->g_gi_m_0 = &g_gi_m_97;
    threadgroup array<uint, int(1280)> g_gi_lo_97;
    (&kernelContext_256)->g_gi_lo_0 = &g_gi_lo_97;
    threadgroup array<uint, int(1280)> g_gi_hi_97;
    (&kernelContext_256)->g_gi_hi_0 = &g_gi_hi_97;
    uint b_67 = id_90.x;
    bool _S2163;
    if(b_67 >= (params_97->body_count_0))
    {
        _S2163 = true;
    }
    else
    {
        _S2163 = ((&kernelContext_256)->params_0->shot_count_0) == 0U;
    }
    if(_S2163)
    {
        _S2163 = true;
    }
    else
    {
        _S2163 = ((&kernelContext_256)->crush_0->enabled_0) == 0U;
    }
    if(_S2163)
    {
        return;
    }
    uint _S2164 = 4U * b_67;
    float4 _S2165 = float4(*((&kernelContext_256)->crush_rw_0+((&kernelContext_256)->crush_0->r_bill_0 + _S2164))) ;
    float _S2166 = _S2165.x;
    if(!(_S2166 > 0.0f))
    {
        return;
    }
    uint _S2167 = lead_of_0(uint(_S2165.y) - 1U, &kernelContext_256);
    float4 _S2168 = float4(*((&kernelContext_256)->crush_rw_0+((&kernelContext_256)->crush_0->r_shot_0 + _S2167))) ;
    uint bw_0 = 7U * b_67;
    float inv_mass_14 = (float4(*((&kernelContext_256)->bodies_0+bw_0)) ).w;
    float _S2169 = _S2168.w;
    if(!(_S2169 > 0.0f))
    {
        _S2163 = true;
    }
    else
    {
        _S2163 = inv_mass_14 == 0.0f;
    }
    if(_S2163)
    {
        return;
    }
    float3 j_27 = _S2168.xyz * float3((_S2166 / _S2169)) ;
    Quat_0 o_15 = quat_of_0(float4(*((&kernelContext_256)->bodies_0+(bw_0 + 1U))) );
    float3 inv_i_0 = (float4(*((&kernelContext_256)->bodies_0+(bw_0 + 2U))) ).xyz;
    float3 _S2170 = cross(to_rubble_0((float4(*((&kernelContext_256)->crush_rw_0+((&kernelContext_256)->crush_0->r_bill_0 + _S2164 + 1U))) ).xyz) - (float4(*((&kernelContext_256)->bodies_0+bw_0)) ).xyz, j_27);
    thread Quat_0 _S2171 = o_15;
    float3 _S2172 = inverse_rotate_0(&_S2171, _S2170);
    float3 _S2173 = inv_i_0 * _S2172;
    thread Quat_0 _S2174 = o_15;
    float3 _S2175 = rotate_0(&_S2174, _S2173);
    uint region_9 = 0U;
    for(;;)
    {
        if(region_9 < 2U)
        {
        }
        else
        {
            break;
        }
        uint w_15 = bw_0 + region_9 * 7U * (&kernelContext_256)->params_0->max_bodies_0;
        uint _S2176 = w_15 + 3U;
        *((&kernelContext_256)->bodies_0+_S2176) = packed_float4(float4((float4(*((&kernelContext_256)->bodies_0+_S2176)) ).xyz + j_27 * float3(inv_mass_14) , (float4(*((&kernelContext_256)->bodies_0+_S2176)) ).w)) ;
        uint _S2177 = w_15 + 4U;
        *((&kernelContext_256)->bodies_0+_S2177) = packed_float4(float4((float4(*((&kernelContext_256)->bodies_0+_S2177)) ).xyz + _S2175, (float4(*((&kernelContext_256)->bodies_0+_S2177)) ).w)) ;
        region_9 = region_9 + 1U;
    }
    return;
}

[[kernel]] void fr_crush_bonds_gate(uint3 id_91 [[thread_position_in_grid]], FractureParams_0 constant* params_98 [[buffer(0)]], atomic<uint> device* atom_98 [[buffer(5)]], uint device* work_98 [[buffer(4)]], uint device* sort_98 [[buffer(11)]], packed_float4 device* loads_98 [[buffer(12)]], packed_float4 device* frames_98 [[buffer(6)]], packed_float4 device* bodies_98 [[buffer(7)]], packed_float4 device* chunks_98 [[buffer(1)]], Record_natural_0 device* manifolds_98 [[buffer(10)]], packed_uint4 device* bonds_99 [[buffer(2)]], uint device* args_98 [[buffer(13)]], uint device* info_98 [[buffer(15)]], ScanParams_0 constant* scan_98 [[buffer(14)]], packed_float4 device* parts_98 [[buffer(3)]], packed_float4 device* colliders_98 [[buffer(8)]], packed_uint4 device* collider_info_98 [[buffer(9)]], packed_float4 device* view_chunks_98 [[buffer(17)]], ViewParams_0 constant* view_98 [[buffer(16)]], packed_float4 device* objects_98 [[buffer(18)]], uint device* shot_bodies_98 [[buffer(20)]], float device* lines_98 [[buffer(19)]], packed_float4 device* geometry_98 [[buffer(21)]], packed_float4 device* shots_98 [[buffer(22)]], packed_float4 device* lp_98 [[buffer(24)]], packed_float4 device* ext_101 [[buffer(23)]], packed_float4 device* engine_contacts_98 [[buffer(25)]], CrushParams_0 constant* crush_98 [[buffer(28)]], packed_float4 device* crush_rw_98 [[buffer(27)]], packed_float4 device* crush_tab_98 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_257;
    (&kernelContext_257)->params_0 = params_98;
    (&kernelContext_257)->atom_0 = atom_98;
    (&kernelContext_257)->work_0 = work_98;
    (&kernelContext_257)->sort_0 = sort_98;
    (&kernelContext_257)->loads_0 = loads_98;
    (&kernelContext_257)->frames_0 = frames_98;
    (&kernelContext_257)->bodies_0 = bodies_98;
    (&kernelContext_257)->chunks_0 = chunks_98;
    (&kernelContext_257)->manifolds_0 = manifolds_98;
    (&kernelContext_257)->bonds_0 = bonds_99;
    (&kernelContext_257)->args_0 = args_98;
    (&kernelContext_257)->info_0 = info_98;
    (&kernelContext_257)->scan_0 = scan_98;
    (&kernelContext_257)->parts_0 = parts_98;
    (&kernelContext_257)->colliders_0 = colliders_98;
    (&kernelContext_257)->collider_info_0 = collider_info_98;
    (&kernelContext_257)->view_chunks_0 = view_chunks_98;
    (&kernelContext_257)->view_0 = view_98;
    (&kernelContext_257)->objects_0 = objects_98;
    (&kernelContext_257)->shot_bodies_0 = shot_bodies_98;
    (&kernelContext_257)->lines_0 = lines_98;
    (&kernelContext_257)->geometry_0 = geometry_98;
    (&kernelContext_257)->shots_0 = shots_98;
    (&kernelContext_257)->lp_0 = lp_98;
    (&kernelContext_257)->ext_0 = ext_101;
    (&kernelContext_257)->engine_contacts_0 = engine_contacts_98;
    (&kernelContext_257)->crush_0 = crush_98;
    (&kernelContext_257)->crush_rw_0 = crush_rw_98;
    (&kernelContext_257)->crush_tab_0 = crush_tab_98;
    threadgroup array<uint, int(1024)> g_scan_98;
    (&kernelContext_257)->g_scan_0 = &g_scan_98;
    threadgroup array<float, int(64)> g_il_best_98;
    (&kernelContext_257)->g_il_best_0 = &g_il_best_98;
    threadgroup array<float, int(256)> g_gi_x_98;
    (&kernelContext_257)->g_gi_x_0 = &g_gi_x_98;
    threadgroup array<float, int(256)> g_gi_m_98;
    (&kernelContext_257)->g_gi_m_0 = &g_gi_m_98;
    threadgroup array<uint, int(1280)> g_gi_lo_98;
    (&kernelContext_257)->g_gi_lo_0 = &g_gi_lo_98;
    threadgroup array<uint, int(1280)> g_gi_hi_98;
    (&kernelContext_257)->g_gi_hi_0 = &g_gi_hi_98;
    bool run_2;
    if((crush_98->enabled_0) != 0U)
    {
        uint _S2178 = a_counters_1(&kernelContext_257);
        uint _S2179 = atomic_load_explicit((&kernelContext_257)->atom_0+(_S2178 + 24U), memory_order_relaxed);
        run_2 = _S2179 != 0U;
    }
    else
    {
        run_2 = false;
    }
    uint _S2180 = a_counters_1(&kernelContext_257);
    atomic_store_explicit((&kernelContext_257)->atom_0+(_S2180 + 24U), 0U, memory_order_relaxed);
    uint _S2181;
    if(run_2)
    {
        uint _S2182 = groups_of_0((&kernelContext_257)->params_0->bond_count_0, 64U);
        _S2181 = _S2182;
    }
    else
    {
        _S2181 = 0U;
    }
    set_args_0(32U, _S2181, &kernelContext_257);
    if(run_2)
    {
        uint _S2183 = groups_of_0((&kernelContext_257)->params_0->chunk_count_0, 64U);
        _S2181 = _S2183;
    }
    else
    {
        _S2181 = 0U;
    }
    set_args_0(33U, _S2181, &kernelContext_257);
    return;
}

[[kernel]] void fr_crush_bonds(uint3 id_92 [[thread_position_in_grid]], FractureParams_0 constant* params_99 [[buffer(0)]], atomic<uint> device* atom_99 [[buffer(5)]], uint device* work_99 [[buffer(4)]], uint device* sort_99 [[buffer(11)]], packed_float4 device* loads_99 [[buffer(12)]], packed_float4 device* frames_99 [[buffer(6)]], packed_float4 device* bodies_99 [[buffer(7)]], packed_float4 device* chunks_99 [[buffer(1)]], Record_natural_0 device* manifolds_99 [[buffer(10)]], packed_uint4 device* bonds_100 [[buffer(2)]], uint device* args_99 [[buffer(13)]], uint device* info_99 [[buffer(15)]], ScanParams_0 constant* scan_99 [[buffer(14)]], packed_float4 device* parts_99 [[buffer(3)]], packed_float4 device* colliders_99 [[buffer(8)]], packed_uint4 device* collider_info_99 [[buffer(9)]], packed_float4 device* view_chunks_99 [[buffer(17)]], ViewParams_0 constant* view_99 [[buffer(16)]], packed_float4 device* objects_99 [[buffer(18)]], uint device* shot_bodies_99 [[buffer(20)]], float device* lines_99 [[buffer(19)]], packed_float4 device* geometry_99 [[buffer(21)]], packed_float4 device* shots_99 [[buffer(22)]], packed_float4 device* lp_99 [[buffer(24)]], packed_float4 device* ext_102 [[buffer(23)]], packed_float4 device* engine_contacts_99 [[buffer(25)]], CrushParams_0 constant* crush_99 [[buffer(28)]], packed_float4 device* crush_rw_99 [[buffer(27)]], packed_float4 device* crush_tab_99 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_258;
    (&kernelContext_258)->params_0 = params_99;
    (&kernelContext_258)->atom_0 = atom_99;
    (&kernelContext_258)->work_0 = work_99;
    (&kernelContext_258)->sort_0 = sort_99;
    (&kernelContext_258)->loads_0 = loads_99;
    (&kernelContext_258)->frames_0 = frames_99;
    (&kernelContext_258)->bodies_0 = bodies_99;
    (&kernelContext_258)->chunks_0 = chunks_99;
    (&kernelContext_258)->manifolds_0 = manifolds_99;
    (&kernelContext_258)->bonds_0 = bonds_100;
    (&kernelContext_258)->args_0 = args_99;
    (&kernelContext_258)->info_0 = info_99;
    (&kernelContext_258)->scan_0 = scan_99;
    (&kernelContext_258)->parts_0 = parts_99;
    (&kernelContext_258)->colliders_0 = colliders_99;
    (&kernelContext_258)->collider_info_0 = collider_info_99;
    (&kernelContext_258)->view_chunks_0 = view_chunks_99;
    (&kernelContext_258)->view_0 = view_99;
    (&kernelContext_258)->objects_0 = objects_99;
    (&kernelContext_258)->shot_bodies_0 = shot_bodies_99;
    (&kernelContext_258)->lines_0 = lines_99;
    (&kernelContext_258)->geometry_0 = geometry_99;
    (&kernelContext_258)->shots_0 = shots_99;
    (&kernelContext_258)->lp_0 = lp_99;
    (&kernelContext_258)->ext_0 = ext_102;
    (&kernelContext_258)->engine_contacts_0 = engine_contacts_99;
    (&kernelContext_258)->crush_0 = crush_99;
    (&kernelContext_258)->crush_rw_0 = crush_rw_99;
    (&kernelContext_258)->crush_tab_0 = crush_tab_99;
    threadgroup array<uint, int(1024)> g_scan_99;
    (&kernelContext_258)->g_scan_0 = &g_scan_99;
    threadgroup array<float, int(64)> g_il_best_99;
    (&kernelContext_258)->g_il_best_0 = &g_il_best_99;
    threadgroup array<float, int(256)> g_gi_x_99;
    (&kernelContext_258)->g_gi_x_0 = &g_gi_x_99;
    threadgroup array<float, int(256)> g_gi_m_99;
    (&kernelContext_258)->g_gi_m_0 = &g_gi_m_99;
    threadgroup array<uint, int(1280)> g_gi_lo_99;
    (&kernelContext_258)->g_gi_lo_0 = &g_gi_lo_99;
    threadgroup array<uint, int(1280)> g_gi_hi_99;
    (&kernelContext_258)->g_gi_hi_0 = &g_gi_hi_99;
    uint i_32 = id_92.x;
    bool _S2184;
    if(i_32 >= (params_99->bond_count_0))
    {
        _S2184 = true;
    }
    else
    {
        _S2184 = ((&kernelContext_258)->crush_0->enabled_0) == 0U;
    }
    if(_S2184)
    {
        _S2184 = true;
    }
    else
    {
        uint _S2185 = w_alive_0(&kernelContext_258);
        _S2184 = (*((&kernelContext_258)->work_0+(_S2185 + i_32))) == 0U;
    }
    if(_S2184)
    {
        return;
    }
    uint4 _S2186 = uint4(*((&kernelContext_258)->bonds_0+i_32)) ;
    uint _S2187 = _S2186.x;
    if((((as_type<uint>(((float4(*((&kernelContext_258)->crush_rw_0+_S2187)) ).w))) | (as_type<uint>(((float4(*((&kernelContext_258)->crush_rw_0+_S2186.y)) ).w)))) & 2U) == 0U)
    {
        return;
    }
    uint _S2188 = w_alive_0(&kernelContext_258);
    *((&kernelContext_258)->work_0+(_S2188 + i_32)) = 0U;
    uint _S2189 = a_dirty_0(&kernelContext_258);
    uint _S2190 = body_of_0(_S2187, &kernelContext_258);
    uint _S2191 = atomic_fetch_or_explicit((&kernelContext_258)->atom_0+(_S2189 + _S2190), 1U, memory_order_relaxed);
    uint _S2192 = a_counters_1(&kernelContext_258);
    uint _S2193 = atomic_fetch_add_explicit((&kernelContext_258)->atom_0+_S2192, 1U, memory_order_relaxed);
    uint _S2194 = atomic_fetch_add_explicit((&kernelContext_258)->atom_0+(_S2192 + 1U), 1U, memory_order_relaxed);
    event_broken_0(i_32, &kernelContext_258);
    return;
}

uint crush_pieces_0(uint k_89, KernelContext_0 thread* kernelContext_259)
{
    if((kernelContext_259->crush_0->mode_1) == 1U)
    {
        return kernelContext_259->crush_0->fragments_0;
    }
    if((kernelContext_259->crush_0->mode_1) == 2U)
    {
        return uint((float4(*(kernelContext_259->crush_tab_0+(2U * k_89 + 1U))) ).w + 0.5f);
    }
    return 0U;
}

[[kernel]] void fr_crush_mark(uint3 id_93 [[thread_position_in_grid]], FractureParams_0 constant* params_100 [[buffer(0)]], atomic<uint> device* atom_100 [[buffer(5)]], uint device* work_100 [[buffer(4)]], uint device* sort_100 [[buffer(11)]], packed_float4 device* loads_100 [[buffer(12)]], packed_float4 device* frames_100 [[buffer(6)]], packed_float4 device* bodies_100 [[buffer(7)]], packed_float4 device* chunks_100 [[buffer(1)]], Record_natural_0 device* manifolds_100 [[buffer(10)]], packed_uint4 device* bonds_101 [[buffer(2)]], uint device* args_100 [[buffer(13)]], uint device* info_100 [[buffer(15)]], ScanParams_0 constant* scan_100 [[buffer(14)]], packed_float4 device* parts_100 [[buffer(3)]], packed_float4 device* colliders_100 [[buffer(8)]], packed_uint4 device* collider_info_100 [[buffer(9)]], packed_float4 device* view_chunks_100 [[buffer(17)]], ViewParams_0 constant* view_100 [[buffer(16)]], packed_float4 device* objects_100 [[buffer(18)]], uint device* shot_bodies_100 [[buffer(20)]], float device* lines_100 [[buffer(19)]], packed_float4 device* geometry_100 [[buffer(21)]], packed_float4 device* shots_100 [[buffer(22)]], packed_float4 device* lp_100 [[buffer(24)]], packed_float4 device* ext_103 [[buffer(23)]], packed_float4 device* engine_contacts_100 [[buffer(25)]], CrushParams_0 constant* crush_100 [[buffer(28)]], packed_float4 device* crush_rw_100 [[buffer(27)]], packed_float4 device* crush_tab_100 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_260;
    (&kernelContext_260)->params_0 = params_100;
    (&kernelContext_260)->atom_0 = atom_100;
    (&kernelContext_260)->work_0 = work_100;
    (&kernelContext_260)->sort_0 = sort_100;
    (&kernelContext_260)->loads_0 = loads_100;
    (&kernelContext_260)->frames_0 = frames_100;
    (&kernelContext_260)->bodies_0 = bodies_100;
    (&kernelContext_260)->chunks_0 = chunks_100;
    (&kernelContext_260)->manifolds_0 = manifolds_100;
    (&kernelContext_260)->bonds_0 = bonds_101;
    (&kernelContext_260)->args_0 = args_100;
    (&kernelContext_260)->info_0 = info_100;
    (&kernelContext_260)->scan_0 = scan_100;
    (&kernelContext_260)->parts_0 = parts_100;
    (&kernelContext_260)->colliders_0 = colliders_100;
    (&kernelContext_260)->collider_info_0 = collider_info_100;
    (&kernelContext_260)->view_chunks_0 = view_chunks_100;
    (&kernelContext_260)->view_0 = view_100;
    (&kernelContext_260)->objects_0 = objects_100;
    (&kernelContext_260)->shot_bodies_0 = shot_bodies_100;
    (&kernelContext_260)->lines_0 = lines_100;
    (&kernelContext_260)->geometry_0 = geometry_100;
    (&kernelContext_260)->shots_0 = shots_100;
    (&kernelContext_260)->lp_0 = lp_100;
    (&kernelContext_260)->ext_0 = ext_103;
    (&kernelContext_260)->engine_contacts_0 = engine_contacts_100;
    (&kernelContext_260)->crush_0 = crush_100;
    (&kernelContext_260)->crush_rw_0 = crush_rw_100;
    (&kernelContext_260)->crush_tab_0 = crush_tab_100;
    threadgroup array<uint, int(1024)> g_scan_100;
    (&kernelContext_260)->g_scan_0 = &g_scan_100;
    threadgroup array<float, int(64)> g_il_best_100;
    (&kernelContext_260)->g_il_best_0 = &g_il_best_100;
    threadgroup array<float, int(256)> g_gi_x_100;
    (&kernelContext_260)->g_gi_x_0 = &g_gi_x_100;
    threadgroup array<float, int(256)> g_gi_m_100;
    (&kernelContext_260)->g_gi_m_0 = &g_gi_m_100;
    threadgroup array<uint, int(1280)> g_gi_lo_100;
    (&kernelContext_260)->g_gi_lo_0 = &g_gi_lo_100;
    threadgroup array<uint, int(1280)> g_gi_hi_100;
    (&kernelContext_260)->g_gi_hi_0 = &g_gi_hi_100;
    uint c_31 = id_93.x;
    bool _S2195;
    if(c_31 >= (params_100->chunk_count_0))
    {
        _S2195 = true;
    }
    else
    {
        _S2195 = ((&kernelContext_260)->crush_0->enabled_0) == 0U;
    }
    if(_S2195)
    {
        return;
    }
    uint _S2196 = crush_flags_0(c_31, &kernelContext_260);
    uint now_0;
    if((_S2196 & 2U) != 0U)
    {
        now_0 = 1U;
    }
    else
    {
        now_0 = 0U;
    }
    uint _S2197 = w_new_0(&kernelContext_260);
    uint device* _S2198 = (&kernelContext_260)->work_0+(_S2197 + c_31);
    bool _S2199 = now_0 != 0U;
    if(_S2199)
    {
        uint _S2200 = crush_pieces_0(c_31, &kernelContext_260);
        now_0 = 1048576U | _S2200;
    }
    else
    {
        now_0 = 0U;
    }
    *_S2198 = now_0;
    if(_S2199)
    {
        uint _S2201 = a_counters_1(&kernelContext_260);
        uint _S2202 = atomic_fetch_add_explicit((&kernelContext_260)->atom_0+(_S2201 + 10U), 1U, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_crush_gate(uint3 id_94 [[thread_position_in_grid]], FractureParams_0 constant* params_101 [[buffer(0)]], atomic<uint> device* atom_101 [[buffer(5)]], uint device* work_101 [[buffer(4)]], uint device* sort_101 [[buffer(11)]], packed_float4 device* loads_101 [[buffer(12)]], packed_float4 device* frames_101 [[buffer(6)]], packed_float4 device* bodies_101 [[buffer(7)]], packed_float4 device* chunks_101 [[buffer(1)]], Record_natural_0 device* manifolds_101 [[buffer(10)]], packed_uint4 device* bonds_102 [[buffer(2)]], uint device* args_101 [[buffer(13)]], uint device* info_101 [[buffer(15)]], ScanParams_0 constant* scan_101 [[buffer(14)]], packed_float4 device* parts_101 [[buffer(3)]], packed_float4 device* colliders_101 [[buffer(8)]], packed_uint4 device* collider_info_101 [[buffer(9)]], packed_float4 device* view_chunks_101 [[buffer(17)]], ViewParams_0 constant* view_101 [[buffer(16)]], packed_float4 device* objects_101 [[buffer(18)]], uint device* shot_bodies_101 [[buffer(20)]], float device* lines_101 [[buffer(19)]], packed_float4 device* geometry_101 [[buffer(21)]], packed_float4 device* shots_101 [[buffer(22)]], packed_float4 device* lp_101 [[buffer(24)]], packed_float4 device* ext_104 [[buffer(23)]], packed_float4 device* engine_contacts_101 [[buffer(25)]], CrushParams_0 constant* crush_101 [[buffer(28)]], packed_float4 device* crush_rw_101 [[buffer(27)]], packed_float4 device* crush_tab_101 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_261;
    (&kernelContext_261)->params_0 = params_101;
    (&kernelContext_261)->atom_0 = atom_101;
    (&kernelContext_261)->work_0 = work_101;
    (&kernelContext_261)->sort_0 = sort_101;
    (&kernelContext_261)->loads_0 = loads_101;
    (&kernelContext_261)->frames_0 = frames_101;
    (&kernelContext_261)->bodies_0 = bodies_101;
    (&kernelContext_261)->chunks_0 = chunks_101;
    (&kernelContext_261)->manifolds_0 = manifolds_101;
    (&kernelContext_261)->bonds_0 = bonds_102;
    (&kernelContext_261)->args_0 = args_101;
    (&kernelContext_261)->info_0 = info_101;
    (&kernelContext_261)->scan_0 = scan_101;
    (&kernelContext_261)->parts_0 = parts_101;
    (&kernelContext_261)->colliders_0 = colliders_101;
    (&kernelContext_261)->collider_info_0 = collider_info_101;
    (&kernelContext_261)->view_chunks_0 = view_chunks_101;
    (&kernelContext_261)->view_0 = view_101;
    (&kernelContext_261)->objects_0 = objects_101;
    (&kernelContext_261)->shot_bodies_0 = shot_bodies_101;
    (&kernelContext_261)->lines_0 = lines_101;
    (&kernelContext_261)->geometry_0 = geometry_101;
    (&kernelContext_261)->shots_0 = shots_101;
    (&kernelContext_261)->lp_0 = lp_101;
    (&kernelContext_261)->ext_0 = ext_104;
    (&kernelContext_261)->engine_contacts_0 = engine_contacts_101;
    (&kernelContext_261)->crush_0 = crush_101;
    (&kernelContext_261)->crush_rw_0 = crush_rw_101;
    (&kernelContext_261)->crush_tab_0 = crush_tab_101;
    threadgroup array<uint, int(1024)> g_scan_101;
    (&kernelContext_261)->g_scan_0 = &g_scan_101;
    threadgroup array<float, int(64)> g_il_best_101;
    (&kernelContext_261)->g_il_best_0 = &g_il_best_101;
    threadgroup array<float, int(256)> g_gi_x_101;
    (&kernelContext_261)->g_gi_x_0 = &g_gi_x_101;
    threadgroup array<float, int(256)> g_gi_m_101;
    (&kernelContext_261)->g_gi_m_0 = &g_gi_m_101;
    threadgroup array<uint, int(1280)> g_gi_lo_101;
    (&kernelContext_261)->g_gi_lo_0 = &g_gi_lo_101;
    threadgroup array<uint, int(1280)> g_gi_hi_101;
    (&kernelContext_261)->g_gi_hi_0 = &g_gi_hi_101;
    bool run_3;
    if((crush_101->enabled_0) != 0U)
    {
        uint _S2203 = a_counters_1(&kernelContext_261);
        uint _S2204 = atomic_load_explicit((&kernelContext_261)->atom_0+(_S2203 + 10U), memory_order_relaxed);
        run_3 = _S2204 != 0U;
    }
    else
    {
        run_3 = false;
    }
    uint _S2205 = a_counters_1(&kernelContext_261);
    atomic_store_explicit((&kernelContext_261)->atom_0+(_S2205 + 10U), 0U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_261)->atom_0+(_S2205 + 7U), 0U, memory_order_relaxed);
    uint _S2206;
    if(run_3)
    {
        uint _S2207 = groups_of_0((&kernelContext_261)->params_0->chunk_count_0, 64U);
        _S2206 = _S2207;
    }
    else
    {
        _S2206 = 0U;
    }
    set_args_0(14U, _S2206, &kernelContext_261);
    if(run_3)
    {
        uint _S2208 = groups_of_0((&kernelContext_261)->params_0->chunk_count_0, 1024U);
        _S2206 = _S2208;
    }
    else
    {
        _S2206 = 0U;
    }
    set_args_0(15U, _S2206, &kernelContext_261);
    int _S2209;
    if(run_3)
    {
        _S2209 = int(1);
    }
    else
    {
        _S2209 = int(0);
    }
    set_args_0(16U, uint(_S2209), &kernelContext_261);
    return;
}

void write_body_0(uint slot_9, float3 pos_1, float inv_mass_15, const Quat_0 thread* orientation_0, float3 inv_inertia_1, uint flags_3, float3 v_23, float3 w_16, KernelContext_0 thread* kernelContext_262)
{
    uint region_10 = 0U;
    for(;;)
    {
        if(region_10 < 2U)
        {
        }
        else
        {
            break;
        }
        uint b_68 = 7U * (slot_9 + region_10 * kernelContext_262->params_0->max_bodies_0);
        *(kernelContext_262->bodies_0+b_68) = packed_float4(float4(pos_1, inv_mass_15)) ;
        packed_float4 device* _S2210 = kernelContext_262->bodies_0+(b_68 + 1U);
        float4 _S2211 = quat_vec_0(orientation_0);
        *_S2210 = packed_float4(_S2211) ;
        *(kernelContext_262->bodies_0+(b_68 + 2U)) = packed_float4(float4(inv_inertia_1, (as_type<float>((flags_3))))) ;
        *(kernelContext_262->bodies_0+(b_68 + 3U)) = packed_float4(float4(v_23, 0.0f)) ;
        packed_float4 device* _S2212 = kernelContext_262->bodies_0+(b_68 + 4U);
        uint _S2213 = frame_step_0(kernelContext_262);
        *_S2212 = packed_float4(float4(w_16, (as_type<float>((_S2213))))) ;
        *(kernelContext_262->bodies_0+(b_68 + 5U)) = packed_float4(float4(0.0f) ) ;
        *(kernelContext_262->bodies_0+(b_68 + 6U)) = packed_float4(float4(0.0f, 0.0f, 0.0f, 1.0f)) ;
        region_10 = region_10 + 1U;
    }
    return;
}

float3 crush_particle_spot_0(uint k_90, uint i_33)
{
    uint h_8 = (k_90 * 2654435761U) ^ (i_33 * 2246822519U);
    uint h_9 = (h_8 ^ (h_8 >> 15U)) * 739982445U;
    uint h_10 = (h_9 ^ (h_9 >> 12U)) * 695872825U;
    uint h_11 = h_10 ^ (h_10 >> 15U);
    return float3(float(h_11 & 1023U), float((h_11 >> 10U) & 1023U), float((h_11 * 2654435761U + 2135587861U) & 1023U)) / float3(511.5f)  - float3(1.0f) ;
}

[[kernel]] void fr_crush_apply(uint3 id_95 [[thread_position_in_grid]], FractureParams_0 constant* params_102 [[buffer(0)]], atomic<uint> device* atom_102 [[buffer(5)]], uint device* work_102 [[buffer(4)]], uint device* sort_102 [[buffer(11)]], packed_float4 device* loads_102 [[buffer(12)]], packed_float4 device* frames_102 [[buffer(6)]], packed_float4 device* bodies_102 [[buffer(7)]], packed_float4 device* chunks_102 [[buffer(1)]], Record_natural_0 device* manifolds_102 [[buffer(10)]], packed_uint4 device* bonds_103 [[buffer(2)]], uint device* args_102 [[buffer(13)]], uint device* info_102 [[buffer(15)]], ScanParams_0 constant* scan_102 [[buffer(14)]], packed_float4 device* parts_102 [[buffer(3)]], packed_float4 device* colliders_102 [[buffer(8)]], packed_uint4 device* collider_info_102 [[buffer(9)]], packed_float4 device* view_chunks_102 [[buffer(17)]], ViewParams_0 constant* view_102 [[buffer(16)]], packed_float4 device* objects_102 [[buffer(18)]], uint device* shot_bodies_102 [[buffer(20)]], float device* lines_102 [[buffer(19)]], packed_float4 device* geometry_102 [[buffer(21)]], packed_float4 device* shots_102 [[buffer(22)]], packed_float4 device* lp_102 [[buffer(24)]], packed_float4 device* ext_105 [[buffer(23)]], packed_float4 device* engine_contacts_102 [[buffer(25)]], CrushParams_0 constant* crush_102 [[buffer(28)]], packed_float4 device* crush_rw_102 [[buffer(27)]], packed_float4 device* crush_tab_102 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_263;
    (&kernelContext_263)->params_0 = params_102;
    (&kernelContext_263)->atom_0 = atom_102;
    (&kernelContext_263)->work_0 = work_102;
    (&kernelContext_263)->sort_0 = sort_102;
    (&kernelContext_263)->loads_0 = loads_102;
    (&kernelContext_263)->frames_0 = frames_102;
    (&kernelContext_263)->bodies_0 = bodies_102;
    (&kernelContext_263)->chunks_0 = chunks_102;
    (&kernelContext_263)->manifolds_0 = manifolds_102;
    (&kernelContext_263)->bonds_0 = bonds_103;
    (&kernelContext_263)->args_0 = args_102;
    (&kernelContext_263)->info_0 = info_102;
    (&kernelContext_263)->scan_0 = scan_102;
    (&kernelContext_263)->parts_0 = parts_102;
    (&kernelContext_263)->colliders_0 = colliders_102;
    (&kernelContext_263)->collider_info_0 = collider_info_102;
    (&kernelContext_263)->view_chunks_0 = view_chunks_102;
    (&kernelContext_263)->view_0 = view_102;
    (&kernelContext_263)->objects_0 = objects_102;
    (&kernelContext_263)->shot_bodies_0 = shot_bodies_102;
    (&kernelContext_263)->lines_0 = lines_102;
    (&kernelContext_263)->geometry_0 = geometry_102;
    (&kernelContext_263)->shots_0 = shots_102;
    (&kernelContext_263)->lp_0 = lp_102;
    (&kernelContext_263)->ext_0 = ext_105;
    (&kernelContext_263)->engine_contacts_0 = engine_contacts_102;
    (&kernelContext_263)->crush_0 = crush_102;
    (&kernelContext_263)->crush_rw_0 = crush_rw_102;
    (&kernelContext_263)->crush_tab_0 = crush_tab_102;
    threadgroup array<uint, int(1024)> g_scan_102;
    (&kernelContext_263)->g_scan_0 = &g_scan_102;
    threadgroup array<float, int(64)> g_il_best_102;
    (&kernelContext_263)->g_il_best_0 = &g_il_best_102;
    threadgroup array<float, int(256)> g_gi_x_102;
    (&kernelContext_263)->g_gi_x_0 = &g_gi_x_102;
    threadgroup array<float, int(256)> g_gi_m_102;
    (&kernelContext_263)->g_gi_m_0 = &g_gi_m_102;
    threadgroup array<uint, int(1280)> g_gi_lo_102;
    (&kernelContext_263)->g_gi_lo_0 = &g_gi_lo_102;
    threadgroup array<uint, int(1280)> g_gi_hi_102;
    (&kernelContext_263)->g_gi_hi_0 = &g_gi_hi_102;
    uint k_91 = id_95.x;
    bool _S2214;
    if(k_91 >= (params_102->chunk_count_0))
    {
        _S2214 = true;
    }
    else
    {
        _S2214 = ((&kernelContext_263)->crush_0->enabled_0) == 0U;
    }
    if(_S2214)
    {
        return;
    }
    float4 _S2215 = float4(*((&kernelContext_263)->crush_rw_0+k_91)) ;
    uint flags_4 = (as_type<uint>((_S2215.w)));
    if((flags_4 & 2U) == 0U)
    {
        return;
    }
    *((&kernelContext_263)->crush_rw_0+k_91) = packed_float4(float4(_S2215.xyz, (as_type<float>((flags_4 & 4294967293U))))) ;
    uint _S2216 = body_of_0(k_91, &kernelContext_263);
    uint bw_1 = 7U * _S2216;
    float4 _S2217 = float4(*((&kernelContext_263)->bodies_0+bw_1)) ;
    Quat_0 orientation_1 = quat_of_0(float4(*((&kernelContext_263)->bodies_0+(bw_1 + 1U))) );
    float3 v_24 = (float4(*((&kernelContext_263)->bodies_0+(bw_1 + 3U))) ).xyz;
    float3 w_17 = (float4(*((&kernelContext_263)->bodies_0+(bw_1 + 4U))) ).xyz;
    uint _S2218 = 4U * k_91;
    float mass_1 = (float4(*((&kernelContext_263)->chunks_0+_S2218)) ).w;
    float volume_1 = (float4(*((&kernelContext_263)->crush_tab_0+(2U * k_91 + 1U))) ).y;
    uint _S2219 = w_rank_0(&kernelContext_263);
    uint device* _S2220 = (&kernelContext_263)->work_0+(_S2219 + k_91);
    uint scanned_0 = *_S2220;
    uint rank_0 = *_S2220 / 1048576U;
    uint _S2221 = crush_pieces_0(k_91, &kernelContext_263);
    if(rank_0 >= ((&kernelContext_263)->crush_0->max_events_0))
    {
        uint _S2222 = a_counters_1(&kernelContext_263);
        uint _S2223 = atomic_fetch_or_explicit((&kernelContext_263)->atom_0+(_S2222 + 3U), 32U, memory_order_relaxed);
    }
    float3 _S2224 = float3(0.0f) ;
    if(((&kernelContext_263)->crush_0->mode_1) == 1U)
    {
        _S2214 = ((&kernelContext_263)->crush_0->fragments_0) > 0U;
    }
    else
    {
        _S2214 = false;
    }
    uint first_6;
    uint n_9;
    uint i_34;
    float3 half_3;
    if(_S2214)
    {
        uint _S2225 = a_counters_1(&kernelContext_263);
        uint _S2226 = atomic_load_explicit((&kernelContext_263)->atom_0+(_S2225 + 8U), memory_order_relaxed);
        uint base_8 = _S2226 + (scanned_0 & 1048575U);
        if((base_8 + (&kernelContext_263)->crush_0->fragments_0) > ((&kernelContext_263)->crush_0->pool_size_0))
        {
            uint _S2227 = atomic_fetch_or_explicit((&kernelContext_263)->atom_0+(_S2225 + 3U), 16U, memory_order_relaxed);
            first_6 = 4294967295U;
        }
        else
        {
            first_6 = base_8;
        }
        thread Quat_0 q_40;
        thread float3 origin_14;
        structure_pose_0(_S2216, bw_1, &q_40, &origin_14, &kernelContext_263);
        float3 _S2228 = (float4(*((&kernelContext_263)->chunks_0+_S2218)) ).xyz;
        thread Quat_0 _S2229 = q_40;
        float3 _S2230 = rotate_0(&_S2229, _S2228);
        float3 _S2231 = origin_14 + _S2230;
        uint _S2232 = 3U * k_91;
        Quat_0 _S2233 = quat_of_0(float4(*((&kernelContext_263)->geometry_0+(_S2232 + 2U))) );
        thread Quat_0 _S2234 = q_40;
        thread Quat_0 _S2235 = _S2233;
        Quat_0 _S2236 = quat_mul_0(&_S2234, &_S2235);
        thread Quat_0 _S2237 = _S2236;
        Quat_0 _S2238 = normalized_0(&_S2237);
        float3 h_12 = (float4(*((&kernelContext_263)->geometry_0+(_S2232 + 1U))) ).xyz;
        thread uint3 g_2 = uint3(int3(int(1)) );
        thread float3 cell_0 = h_12;
        n_9 = (&kernelContext_263)->crush_0->fragments_0;
        for(;;)
        {
            if(n_9 > 1U)
            {
            }
            else
            {
                break;
            }
            if((cell_0.x) >= (cell_0.y))
            {
                _S2214 = (cell_0.x) >= (cell_0.z);
            }
            else
            {
                _S2214 = false;
            }
            if(_S2214)
            {
                i_34 = 0U;
            }
            else
            {
                if((cell_0.y) >= (cell_0.z))
                {
                    i_34 = 1U;
                }
                else
                {
                    i_34 = 2U;
                }
            }
            g_2[i_34] = g_2[i_34] * 2U;
            cell_0[i_34] = cell_0[i_34] * 0.5f;
            n_9 = n_9 >> 1U;
        }
        float box_volume_0 = 8.0f * h_12.x * h_12.y * h_12.z;
        float shrink_0;
        if(box_volume_0 > 0.0f)
        {
            shrink_0 = min(0.94999998807907104f, pow(volume_1 / box_volume_0, 0.3333333432674408f));
        }
        else
        {
            shrink_0 = 0.94999998807907104f;
        }
        float3 half_4 = cell_0 * float3(shrink_0) ;
        float mf_0 = mass_1 / float((&kernelContext_263)->crush_0->fragments_0);
        float _S2239 = half_4.y;
        float _S2240 = _S2239 * _S2239;
        float _S2241 = half_4.z;
        float _S2242 = _S2241 * _S2241;
        float _S2243 = half_4.x;
        float _S2244 = _S2243 * _S2243;
        float3 inertia_2 = float3((mf_0 / 3.0f))  * float3(_S2240 + _S2242, _S2244 + _S2242, _S2244 + _S2240);
        float3 _S2245 = float3(1.0f / inertia_2.x, 1.0f / inertia_2.y, 1.0f / inertia_2.z);
        thread Quat_0 _S2246 = _S2238;
        Quat_0 _S2247 = rot_to_rubble_0(&_S2246);
        float _S2248 = (float4(*((&kernelContext_263)->chunks_0+(_S2218 + 3U))) ).x;
        float _S2249 = min(_S2243, min(_S2239, _S2241));
        i_34 = 0U;
        for(;;)
        {
            if(i_34 < ((&kernelContext_263)->crush_0->fragments_0))
            {
                _S2214 = first_6 != 4294967295U;
            }
            else
            {
                _S2214 = false;
            }
            if(_S2214)
            {
            }
            else
            {
                break;
            }
            uint _S2250 = i_34 % g_2.x;
            uint _S2251 = i_34 / g_2.x;
            uint _S2252 = _S2251 % g_2.y;
            uint _S2253 = i_34 / (g_2.x * g_2.y);
            float3 offset_0 = - h_12 + cell_0 * (float3(2.0f)  * float3(uint3(_S2250, _S2252, _S2253)) + float3(1.0f) );
            thread Quat_0 _S2254 = _S2238;
            float3 _S2255 = rotate_0(&_S2254, offset_0);
            float3 x_10 = to_rubble_0(_S2231 + _S2255);
            float4 _S2256 = float4(*((&kernelContext_263)->crush_tab_0+((&kernelContext_263)->crush_0->t_pool_0 + first_6 + i_34))) ;
            uint fs_0 = (as_type<uint>((_S2256.x)));
            uint fc_3 = (as_type<uint>((_S2256.y)));
            float _S2257 = 1.0f / mf_0;
            float3 _S2258 = v_24 + cross(w_17, x_10 - _S2217.xyz);
            thread Quat_0 _S2259 = _S2247;
            write_body_0(fs_0, x_10, _S2257, &_S2259, _S2245, 9U, _S2258, w_17, &kernelContext_263);
            uint _S2260 = 4U * fc_3;
            uint _S2261 = _S2260 + 1U;
            *((&kernelContext_263)->colliders_0+_S2261) = packed_float4(float4(0.0f, 0.0f, 0.0f, (float4(*((&kernelContext_263)->colliders_0+_S2261)) ).w)) ;
            *((&kernelContext_263)->colliders_0+(_S2260 + 2U)) = packed_float4(float4(0.0f, 0.0f, 0.0f, 1.0f)) ;
            *((&kernelContext_263)->colliders_0+(_S2260 + 3U)) = packed_float4(float4(half_4, length(half_4))) ;
            uint _S2262 = 2U * fc_3;
            *((&kernelContext_263)->collider_info_0+_S2262) = packed_uint4(uint4(4294967295U, fs_0, 2U, (uint4(*((&kernelContext_263)->collider_info_0+_S2262)) ).w)) ;
            *((&kernelContext_263)->collider_info_0+(_S2262 + 1U)) = packed_uint4(uint4((as_type<uint>((mf_0))), (as_type<uint>((_S2248))), (as_type<uint>((_S2249))), 0U)) ;
            i_34 = i_34 + 1U;
        }
        half_3 = half_4;
    }
    else
    {
        first_6 = 4294967295U;
        half_3 = _S2224;
    }
    if(((&kernelContext_263)->crush_0->mode_1) == 2U)
    {
        _S2214 = _S2221 > 0U;
    }
    else
    {
        _S2214 = false;
    }
    if(_S2214)
    {
        uint _S2263 = a_counters_1(&kernelContext_263);
        uint _S2264 = atomic_load_explicit((&kernelContext_263)->atom_0+(_S2263 + 8U), memory_order_relaxed);
        uint base_9 = _S2264 + (scanned_0 & 1048575U);
        if((base_9 + _S2221) > ((&kernelContext_263)->crush_0->pool_size_0))
        {
            uint _S2265 = atomic_fetch_or_explicit((&kernelContext_263)->atom_0+(_S2263 + 3U), 16U, memory_order_relaxed);
        }
        else
        {
            first_6 = base_9;
        }
        thread Quat_0 q_41;
        thread float3 origin_15;
        structure_pose_0(_S2216, bw_1, &q_41, &origin_15, &kernelContext_263);
        float3 _S2266 = (float4(*((&kernelContext_263)->chunks_0+_S2218)) ).xyz;
        thread Quat_0 _S2267 = q_41;
        float3 _S2268 = rotate_0(&_S2267, _S2266);
        float3 _S2269 = origin_15 + _S2268;
        uint _S2270 = 3U * k_91;
        Quat_0 _S2271 = quat_of_0(float4(*((&kernelContext_263)->geometry_0+(_S2270 + 2U))) );
        thread Quat_0 _S2272 = q_41;
        thread Quat_0 _S2273 = _S2271;
        Quat_0 _S2274 = quat_mul_0(&_S2272, &_S2273);
        thread Quat_0 _S2275 = _S2274;
        Quat_0 _S2276 = normalized_0(&_S2275);
        float3 h_13 = (float4(*((&kernelContext_263)->geometry_0+(_S2270 + 1U))) ).xyz;
        float _S2277 = float(_S2221);
        float _S2278 = max(pow(0.75f * volume_1 / (3.14159274101257324f * _S2277), 0.3333333432674408f), 0.0020000000949949f);
        float3 _S2279 = float3(_S2278, _S2278, _S2278);
        float _S2280 = mass_1 / _S2277;
        float _S2281 = (float4(*((&kernelContext_263)->chunks_0+(_S2218 + 3U))) ).x;
        float3 _S2282 = max(h_13 - float3(_S2278) , float3(0.25f)  * h_13);
        i_34 = 0U;
        float3 mean_4 = _S2224;
        for(;;)
        {
            if(i_34 < _S2221)
            {
            }
            else
            {
                break;
            }
            float3 mean_5 = mean_4 + crush_particle_spot_0(k_91, i_34);
            i_34 = i_34 + 1U;
            mean_4 = mean_5;
        }
        float3 mean_6 = mean_4 / float3(_S2277) ;
        i_34 = 0U;
        for(;;)
        {
            if(i_34 < _S2221)
            {
                _S2214 = first_6 != 4294967295U;
            }
            else
            {
                _S2214 = false;
            }
            if(_S2214)
            {
            }
            else
            {
                break;
            }
            float3 _S2283 = _S2282 * (crush_particle_spot_0(k_91, i_34) - mean_6);
            thread Quat_0 _S2284 = _S2276;
            float3 _S2285 = rotate_0(&_S2284, _S2283);
            float3 x_11 = to_rubble_0(_S2269 + _S2285);
            float4 _S2286 = float4(*((&kernelContext_263)->crush_tab_0+((&kernelContext_263)->crush_0->t_pool_0 + first_6 + i_34))) ;
            uint fs_1 = (as_type<uint>((_S2286.x)));
            uint fc_4 = (as_type<uint>((_S2286.y)));
            float _S2287 = 1.0f / _S2280;
            float4 _S2288 = float4(0.0f, 0.0f, 0.0f, 1.0f);
            Quat_0 _S2289 = quat_of_0(_S2288);
            if(((&kernelContext_263)->crush_0->particle_ccd_0) != 0U)
            {
                n_9 = 33024U;
            }
            else
            {
                n_9 = 0U;
            }
            uint _S2290 = 9U | n_9;
            float3 _S2291 = v_24 + cross(w_17, x_11 - _S2217.xyz);
            thread Quat_0 _S2292 = _S2289;
            write_body_0(fs_1, x_11, _S2287, &_S2292, _S2224, _S2290, _S2291, _S2224, &kernelContext_263);
            uint _S2293 = 4U * fc_4;
            uint _S2294 = _S2293 + 1U;
            *((&kernelContext_263)->colliders_0+_S2294) = packed_float4(float4(0.0f, 0.0f, 0.0f, (float4(*((&kernelContext_263)->colliders_0+_S2294)) ).w)) ;
            *((&kernelContext_263)->colliders_0+(_S2293 + 2U)) = packed_float4(_S2288) ;
            *((&kernelContext_263)->colliders_0+(_S2293 + 3U)) = packed_float4(float4(_S2278, 0.0f, 0.0f, _S2278)) ;
            uint _S2295 = 2U * fc_4;
            *((&kernelContext_263)->collider_info_0+_S2295) = packed_uint4(uint4(4294967295U, fs_1, 2U, (uint4(*((&kernelContext_263)->collider_info_0+_S2295)) ).w)) ;
            *((&kernelContext_263)->collider_info_0+(_S2295 + 1U)) = packed_uint4(uint4((as_type<uint>((_S2280))), (as_type<uint>((_S2281))), (as_type<uint>((_S2278))), 0U)) ;
            i_34 = i_34 + 1U;
        }
        half_3 = _S2279;
    }
    if(rank_0 < ((&kernelContext_263)->crush_0->max_events_0))
    {
        uint ev_0 = (&kernelContext_263)->crush_0->r_events_0 + 6U * rank_0;
        *((&kernelContext_263)->crush_rw_0+ev_0) = packed_float4(float4((as_type<float>((k_91))), (as_type<float>((first_6))), (as_type<float>((flags_4 >> 4U))), _S2215.x)) ;
        *((&kernelContext_263)->crush_rw_0+(ev_0 + 1U)) = packed_float4(float4(_S2217.xyz, mass_1)) ;
        packed_float4 device* _S2296 = (&kernelContext_263)->crush_rw_0+(ev_0 + 2U);
        thread Quat_0 _S2297 = orientation_1;
        float4 _S2298 = quat_vec_0(&_S2297);
        *_S2296 = packed_float4(_S2298) ;
        *((&kernelContext_263)->crush_rw_0+(ev_0 + 3U)) = packed_float4(float4(v_24, _S2215.y)) ;
        *((&kernelContext_263)->crush_rw_0+(ev_0 + 4U)) = packed_float4(float4(w_17, _S2215.z)) ;
        *((&kernelContext_263)->crush_rw_0+(ev_0 + 5U)) = packed_float4(float4(half_3, volume_1)) ;
    }
    float3 park_0 = float3(float(_S2216 % 1024U) * (&kernelContext_263)->crush_0->park_step_0, (&kernelContext_263)->crush_0->park_y_0, float(_S2216 / 1024U) * (&kernelContext_263)->crush_0->park_step_0);
    thread Quat_0 _S2299 = orientation_1;
    write_body_0(_S2216, park_0, 0.0f, &_S2299, _S2224, 0U, _S2224, _S2224, &kernelContext_263);
    return;
}

[[kernel]] void fr_crush_end(uint3 id_96 [[thread_position_in_grid]], FractureParams_0 constant* params_103 [[buffer(0)]], atomic<uint> device* atom_103 [[buffer(5)]], uint device* work_103 [[buffer(4)]], uint device* sort_103 [[buffer(11)]], packed_float4 device* loads_103 [[buffer(12)]], packed_float4 device* frames_103 [[buffer(6)]], packed_float4 device* bodies_103 [[buffer(7)]], packed_float4 device* chunks_103 [[buffer(1)]], Record_natural_0 device* manifolds_103 [[buffer(10)]], packed_uint4 device* bonds_104 [[buffer(2)]], uint device* args_103 [[buffer(13)]], uint device* info_103 [[buffer(15)]], ScanParams_0 constant* scan_103 [[buffer(14)]], packed_float4 device* parts_103 [[buffer(3)]], packed_float4 device* colliders_103 [[buffer(8)]], packed_uint4 device* collider_info_103 [[buffer(9)]], packed_float4 device* view_chunks_103 [[buffer(17)]], ViewParams_0 constant* view_103 [[buffer(16)]], packed_float4 device* objects_103 [[buffer(18)]], uint device* shot_bodies_103 [[buffer(20)]], float device* lines_103 [[buffer(19)]], packed_float4 device* geometry_103 [[buffer(21)]], packed_float4 device* shots_103 [[buffer(22)]], packed_float4 device* lp_103 [[buffer(24)]], packed_float4 device* ext_106 [[buffer(23)]], packed_float4 device* engine_contacts_103 [[buffer(25)]], CrushParams_0 constant* crush_103 [[buffer(28)]], packed_float4 device* crush_rw_103 [[buffer(27)]], packed_float4 device* crush_tab_103 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_264;
    (&kernelContext_264)->params_0 = params_103;
    (&kernelContext_264)->atom_0 = atom_103;
    (&kernelContext_264)->work_0 = work_103;
    (&kernelContext_264)->sort_0 = sort_103;
    (&kernelContext_264)->loads_0 = loads_103;
    (&kernelContext_264)->frames_0 = frames_103;
    (&kernelContext_264)->bodies_0 = bodies_103;
    (&kernelContext_264)->chunks_0 = chunks_103;
    (&kernelContext_264)->manifolds_0 = manifolds_103;
    (&kernelContext_264)->bonds_0 = bonds_104;
    (&kernelContext_264)->args_0 = args_103;
    (&kernelContext_264)->info_0 = info_103;
    (&kernelContext_264)->scan_0 = scan_103;
    (&kernelContext_264)->parts_0 = parts_103;
    (&kernelContext_264)->colliders_0 = colliders_103;
    (&kernelContext_264)->collider_info_0 = collider_info_103;
    (&kernelContext_264)->view_chunks_0 = view_chunks_103;
    (&kernelContext_264)->view_0 = view_103;
    (&kernelContext_264)->objects_0 = objects_103;
    (&kernelContext_264)->shot_bodies_0 = shot_bodies_103;
    (&kernelContext_264)->lines_0 = lines_103;
    (&kernelContext_264)->geometry_0 = geometry_103;
    (&kernelContext_264)->shots_0 = shots_103;
    (&kernelContext_264)->lp_0 = lp_103;
    (&kernelContext_264)->ext_0 = ext_106;
    (&kernelContext_264)->engine_contacts_0 = engine_contacts_103;
    (&kernelContext_264)->crush_0 = crush_103;
    (&kernelContext_264)->crush_rw_0 = crush_rw_103;
    (&kernelContext_264)->crush_tab_0 = crush_tab_103;
    threadgroup array<uint, int(1024)> g_scan_103;
    (&kernelContext_264)->g_scan_0 = &g_scan_103;
    threadgroup array<float, int(64)> g_il_best_103;
    (&kernelContext_264)->g_il_best_0 = &g_il_best_103;
    threadgroup array<float, int(256)> g_gi_x_103;
    (&kernelContext_264)->g_gi_x_0 = &g_gi_x_103;
    threadgroup array<float, int(256)> g_gi_m_103;
    (&kernelContext_264)->g_gi_m_0 = &g_gi_m_103;
    threadgroup array<uint, int(1280)> g_gi_lo_103;
    (&kernelContext_264)->g_gi_lo_0 = &g_gi_lo_103;
    threadgroup array<uint, int(1280)> g_gi_hi_103;
    (&kernelContext_264)->g_gi_hi_0 = &g_gi_hi_103;
    uint blocks_2 = (params_103->chunk_count_0 + 1023U) / 1024U;
    uint _S2300 = scan_new_blocks_0(&kernelContext_264);
    uint device* _S2301 = (&kernelContext_264)->work_0+(_S2300 + blocks_2);
    uint total_3 = *_S2301;
    uint events_0 = *_S2301 / 1048576U;
    uint _S2302 = a_counters_1(&kernelContext_264);
    atomic_store_explicit((&kernelContext_264)->atom_0+(_S2302 + 7U), events_0, memory_order_relaxed);
    uint _S2303 = atomic_fetch_add_explicit((&kernelContext_264)->atom_0+(_S2302 + 9U), events_0, memory_order_relaxed);
    uint _S2304 = atomic_fetch_add_explicit((&kernelContext_264)->atom_0+(_S2302 + 8U), total_3 & 1048575U, memory_order_relaxed);
    return;
}

uint h_base_0(KernelContext_0 thread* kernelContext_265)
{
    uint _S2305 = a_cover_0(kernelContext_265);
    return _S2305 + 128U * kernelContext_265->params_0->body_count_0;
}

uint h_base_1(KernelContext_0 thread* kernelContext_266)
{
    uint _S2306 = a_cover_0(kernelContext_266);
    return _S2306 + 128U * kernelContext_266->params_0->body_count_0;
}

uint h_removed_0(KernelContext_0 thread* kernelContext_267)
{
    uint _S2307 = h_base_1(kernelContext_267);
    return _S2307 + 12U;
}

uint h_dirty_0(KernelContext_0 thread* kernelContext_268)
{
    uint _S2308 = h_removed_0(kernelContext_268);
    return _S2308 + kernelContext_268->params_0->chunk_count_0;
}

[[kernel]] void fr_host_dirty(uint3 id_97 [[thread_position_in_grid]], FractureParams_0 constant* params_104 [[buffer(0)]], atomic<uint> device* atom_104 [[buffer(5)]], uint device* work_104 [[buffer(4)]], uint device* sort_104 [[buffer(11)]], packed_float4 device* loads_104 [[buffer(12)]], packed_float4 device* frames_104 [[buffer(6)]], packed_float4 device* bodies_104 [[buffer(7)]], packed_float4 device* chunks_104 [[buffer(1)]], Record_natural_0 device* manifolds_104 [[buffer(10)]], packed_uint4 device* bonds_105 [[buffer(2)]], uint device* args_104 [[buffer(13)]], uint device* info_104 [[buffer(15)]], ScanParams_0 constant* scan_104 [[buffer(14)]], packed_float4 device* parts_104 [[buffer(3)]], packed_float4 device* colliders_104 [[buffer(8)]], packed_uint4 device* collider_info_104 [[buffer(9)]], packed_float4 device* view_chunks_104 [[buffer(17)]], ViewParams_0 constant* view_104 [[buffer(16)]], packed_float4 device* objects_104 [[buffer(18)]], uint device* shot_bodies_104 [[buffer(20)]], float device* lines_104 [[buffer(19)]], packed_float4 device* geometry_104 [[buffer(21)]], packed_float4 device* shots_104 [[buffer(22)]], packed_float4 device* lp_104 [[buffer(24)]], packed_float4 device* ext_107 [[buffer(23)]], packed_float4 device* engine_contacts_104 [[buffer(25)]], CrushParams_0 constant* crush_104 [[buffer(28)]], packed_float4 device* crush_rw_104 [[buffer(27)]], packed_float4 device* crush_tab_104 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_269;
    (&kernelContext_269)->params_0 = params_104;
    (&kernelContext_269)->atom_0 = atom_104;
    (&kernelContext_269)->work_0 = work_104;
    (&kernelContext_269)->sort_0 = sort_104;
    (&kernelContext_269)->loads_0 = loads_104;
    (&kernelContext_269)->frames_0 = frames_104;
    (&kernelContext_269)->bodies_0 = bodies_104;
    (&kernelContext_269)->chunks_0 = chunks_104;
    (&kernelContext_269)->manifolds_0 = manifolds_104;
    (&kernelContext_269)->bonds_0 = bonds_105;
    (&kernelContext_269)->args_0 = args_104;
    (&kernelContext_269)->info_0 = info_104;
    (&kernelContext_269)->scan_0 = scan_104;
    (&kernelContext_269)->parts_0 = parts_104;
    (&kernelContext_269)->colliders_0 = colliders_104;
    (&kernelContext_269)->collider_info_0 = collider_info_104;
    (&kernelContext_269)->view_chunks_0 = view_chunks_104;
    (&kernelContext_269)->view_0 = view_104;
    (&kernelContext_269)->objects_0 = objects_104;
    (&kernelContext_269)->shot_bodies_0 = shot_bodies_104;
    (&kernelContext_269)->lines_0 = lines_104;
    (&kernelContext_269)->geometry_0 = geometry_104;
    (&kernelContext_269)->shots_0 = shots_104;
    (&kernelContext_269)->lp_0 = lp_104;
    (&kernelContext_269)->ext_0 = ext_107;
    (&kernelContext_269)->engine_contacts_0 = engine_contacts_104;
    (&kernelContext_269)->crush_0 = crush_104;
    (&kernelContext_269)->crush_rw_0 = crush_rw_104;
    (&kernelContext_269)->crush_tab_0 = crush_tab_104;
    threadgroup array<uint, int(1024)> g_scan_104;
    (&kernelContext_269)->g_scan_0 = &g_scan_104;
    threadgroup array<float, int(64)> g_il_best_104;
    (&kernelContext_269)->g_il_best_0 = &g_il_best_104;
    threadgroup array<float, int(256)> g_gi_x_104;
    (&kernelContext_269)->g_gi_x_0 = &g_gi_x_104;
    threadgroup array<float, int(256)> g_gi_m_104;
    (&kernelContext_269)->g_gi_m_0 = &g_gi_m_104;
    threadgroup array<uint, int(1280)> g_gi_lo_104;
    (&kernelContext_269)->g_gi_lo_0 = &g_gi_lo_104;
    threadgroup array<uint, int(1280)> g_gi_hi_104;
    (&kernelContext_269)->g_gi_hi_0 = &g_gi_hi_104;
    uint i_35 = id_97.x;
    uint _S2309 = h_base_0(&kernelContext_269);
    uint _S2310 = atomic_load_explicit((&kernelContext_269)->atom_0+(_S2309 + 1U), memory_order_relaxed);
    if(i_35 >= _S2310)
    {
        return;
    }
    uint _S2311 = h_dirty_0(&kernelContext_269);
    uint c_32 = atomic_load_explicit((&kernelContext_269)->atom_0+(_S2311 + i_35), memory_order_relaxed);
    bool _S2312 = live_0(c_32, &kernelContext_269);
    if(!_S2312)
    {
        return;
    }
    uint _S2313 = a_dirty_0(&kernelContext_269);
    uint _S2314 = body_of_0(c_32, &kernelContext_269);
    uint _S2315 = atomic_fetch_or_explicit((&kernelContext_269)->atom_0+(_S2313 + _S2314), 1U, memory_order_relaxed);
    uint _S2316 = a_counters_1(&kernelContext_269);
    uint _S2317 = atomic_fetch_add_explicit((&kernelContext_269)->atom_0+_S2316, 1U, memory_order_relaxed);
    return;
}

uint h_loads_0(KernelContext_0 thread* kernelContext_270)
{
    uint _S2318 = h_dirty_0(kernelContext_270);
    return _S2318 + kernelContext_270->params_0->chunk_count_0;
}

float h_float_0(uint at_29, KernelContext_0 thread* kernelContext_271)
{
    uint _S2319 = atomic_load_explicit(kernelContext_271->atom_0+at_29, memory_order_relaxed);
    return (as_type<float>((_S2319)));
}

float h_float_1(uint at_30, KernelContext_0 thread* kernelContext_272)
{
    uint _S2320 = atomic_load_explicit(kernelContext_272->atom_0+at_30, memory_order_relaxed);
    return (as_type<float>((_S2320)));
}

float3 h_load_0(uint at_31, KernelContext_0 thread* kernelContext_273)
{
    float _S2321 = h_float_1(at_31, kernelContext_273);
    float _S2322 = h_float_1(at_31 + 1U, kernelContext_273);
    float _S2323 = h_float_1(at_31 + 2U, kernelContext_273);
    return float3(_S2321, _S2322, _S2323);
}

[[kernel]] void fr_host_loads(uint3 id_98 [[thread_position_in_grid]], FractureParams_0 constant* params_105 [[buffer(0)]], atomic<uint> device* atom_105 [[buffer(5)]], uint device* work_105 [[buffer(4)]], uint device* sort_105 [[buffer(11)]], packed_float4 device* loads_105 [[buffer(12)]], packed_float4 device* frames_105 [[buffer(6)]], packed_float4 device* bodies_105 [[buffer(7)]], packed_float4 device* chunks_105 [[buffer(1)]], Record_natural_0 device* manifolds_105 [[buffer(10)]], packed_uint4 device* bonds_106 [[buffer(2)]], uint device* args_105 [[buffer(13)]], uint device* info_105 [[buffer(15)]], ScanParams_0 constant* scan_105 [[buffer(14)]], packed_float4 device* parts_105 [[buffer(3)]], packed_float4 device* colliders_105 [[buffer(8)]], packed_uint4 device* collider_info_105 [[buffer(9)]], packed_float4 device* view_chunks_105 [[buffer(17)]], ViewParams_0 constant* view_105 [[buffer(16)]], packed_float4 device* objects_105 [[buffer(18)]], uint device* shot_bodies_105 [[buffer(20)]], float device* lines_105 [[buffer(19)]], packed_float4 device* geometry_105 [[buffer(21)]], packed_float4 device* shots_105 [[buffer(22)]], packed_float4 device* lp_105 [[buffer(24)]], packed_float4 device* ext_108 [[buffer(23)]], packed_float4 device* engine_contacts_105 [[buffer(25)]], CrushParams_0 constant* crush_105 [[buffer(28)]], packed_float4 device* crush_rw_105 [[buffer(27)]], packed_float4 device* crush_tab_105 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_274;
    (&kernelContext_274)->params_0 = params_105;
    (&kernelContext_274)->atom_0 = atom_105;
    (&kernelContext_274)->work_0 = work_105;
    (&kernelContext_274)->sort_0 = sort_105;
    (&kernelContext_274)->loads_0 = loads_105;
    (&kernelContext_274)->frames_0 = frames_105;
    (&kernelContext_274)->bodies_0 = bodies_105;
    (&kernelContext_274)->chunks_0 = chunks_105;
    (&kernelContext_274)->manifolds_0 = manifolds_105;
    (&kernelContext_274)->bonds_0 = bonds_106;
    (&kernelContext_274)->args_0 = args_105;
    (&kernelContext_274)->info_0 = info_105;
    (&kernelContext_274)->scan_0 = scan_105;
    (&kernelContext_274)->parts_0 = parts_105;
    (&kernelContext_274)->colliders_0 = colliders_105;
    (&kernelContext_274)->collider_info_0 = collider_info_105;
    (&kernelContext_274)->view_chunks_0 = view_chunks_105;
    (&kernelContext_274)->view_0 = view_105;
    (&kernelContext_274)->objects_0 = objects_105;
    (&kernelContext_274)->shot_bodies_0 = shot_bodies_105;
    (&kernelContext_274)->lines_0 = lines_105;
    (&kernelContext_274)->geometry_0 = geometry_105;
    (&kernelContext_274)->shots_0 = shots_105;
    (&kernelContext_274)->lp_0 = lp_105;
    (&kernelContext_274)->ext_0 = ext_108;
    (&kernelContext_274)->engine_contacts_0 = engine_contacts_105;
    (&kernelContext_274)->crush_0 = crush_105;
    (&kernelContext_274)->crush_rw_0 = crush_rw_105;
    (&kernelContext_274)->crush_tab_0 = crush_tab_105;
    threadgroup array<uint, int(1024)> g_scan_105;
    (&kernelContext_274)->g_scan_0 = &g_scan_105;
    threadgroup array<float, int(64)> g_il_best_105;
    (&kernelContext_274)->g_il_best_0 = &g_il_best_105;
    threadgroup array<float, int(256)> g_gi_x_105;
    (&kernelContext_274)->g_gi_x_0 = &g_gi_x_105;
    threadgroup array<float, int(256)> g_gi_m_105;
    (&kernelContext_274)->g_gi_m_0 = &g_gi_m_105;
    threadgroup array<uint, int(1280)> g_gi_lo_105;
    (&kernelContext_274)->g_gi_lo_0 = &g_gi_lo_105;
    threadgroup array<uint, int(1280)> g_gi_hi_105;
    (&kernelContext_274)->g_gi_hi_0 = &g_gi_hi_105;
    uint k_92 = id_98.x;
    bool _S2324 = live_0(k_92, &kernelContext_274);
    if(!_S2324)
    {
        return;
    }
    uint _S2325 = h_loads_0(&kernelContext_274);
    uint at_32 = _S2325 + 8U * k_92;
    float3 _S2326 = h_load_0(at_32, &kernelContext_274);
    float3 _S2327 = h_load_0(at_32 + 4U, &kernelContext_274);
    float3 _S2328 = float3(0.0f) ;
    bool _S2329;
    if(all(_S2326 == _S2328))
    {
        _S2329 = all(_S2327 == _S2328);
    }
    else
    {
        _S2329 = false;
    }
    if(_S2329)
    {
        return;
    }
    float3 total_4 = (float4(*((&kernelContext_274)->loads_0+k_92)) ).yzw + _S2326;
    bool lp_on_0 = ((&kernelContext_274)->params_0->load_model_0) == 1U;
    float4 lf_1;
    if(lp_on_0)
    {
        uint _S2330 = l_vec_0(&kernelContext_274);
        lf_1 = float4(*((&kernelContext_274)->loads_0+(_S2330 + 2U * k_92))) ;
    }
    else
    {
        lf_1 = float4(0.0f) ;
    }
    float4 lm_1;
    if(lp_on_0)
    {
        uint _S2331 = l_vec_0(&kernelContext_274);
        lm_1 = float4(*((&kernelContext_274)->loads_0+(_S2331 + 2U * k_92 + 1U))) ;
    }
    else
    {
        lm_1 = float4(0.0f) ;
    }
    *((&kernelContext_274)->loads_0+k_92) = packed_float4(float4(length(total_4), total_4)) ;
    if(lp_on_0)
    {
        uint _S2332 = l_vec_0(&kernelContext_274);
        uint _S2333 = _S2332 + 2U * k_92;
        *((&kernelContext_274)->loads_0+_S2333) = packed_float4(float4(lf_1.xyz + _S2326, lf_1.w)) ;
        *((&kernelContext_274)->loads_0+(_S2333 + 1U)) = packed_float4(float4(lm_1.xyz + _S2327, lm_1.w)) ;
    }
    return;
}

uint h_sums_0(KernelContext_0 thread* kernelContext_275)
{
    uint _S2334 = h_loads_0(kernelContext_275);
    return _S2334 + 8U * kernelContext_275->params_0->chunk_count_0;
}

uint h_cut_0(KernelContext_0 thread* kernelContext_276)
{
    uint _S2335 = h_sums_0(kernelContext_276);
    return _S2335 + 12U * kernelContext_276->params_0->body_count_0;
}

[[kernel]] void fr_host_cut(uint3 id_99 [[thread_position_in_grid]], FractureParams_0 constant* params_106 [[buffer(0)]], atomic<uint> device* atom_106 [[buffer(5)]], uint device* work_106 [[buffer(4)]], uint device* sort_106 [[buffer(11)]], packed_float4 device* loads_106 [[buffer(12)]], packed_float4 device* frames_106 [[buffer(6)]], packed_float4 device* bodies_106 [[buffer(7)]], packed_float4 device* chunks_106 [[buffer(1)]], Record_natural_0 device* manifolds_106 [[buffer(10)]], packed_uint4 device* bonds_107 [[buffer(2)]], uint device* args_106 [[buffer(13)]], uint device* info_106 [[buffer(15)]], ScanParams_0 constant* scan_106 [[buffer(14)]], packed_float4 device* parts_106 [[buffer(3)]], packed_float4 device* colliders_106 [[buffer(8)]], packed_uint4 device* collider_info_106 [[buffer(9)]], packed_float4 device* view_chunks_106 [[buffer(17)]], ViewParams_0 constant* view_106 [[buffer(16)]], packed_float4 device* objects_106 [[buffer(18)]], uint device* shot_bodies_106 [[buffer(20)]], float device* lines_106 [[buffer(19)]], packed_float4 device* geometry_106 [[buffer(21)]], packed_float4 device* shots_106 [[buffer(22)]], packed_float4 device* lp_106 [[buffer(24)]], packed_float4 device* ext_109 [[buffer(23)]], packed_float4 device* engine_contacts_106 [[buffer(25)]], CrushParams_0 constant* crush_106 [[buffer(28)]], packed_float4 device* crush_rw_106 [[buffer(27)]], packed_float4 device* crush_tab_106 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_277;
    (&kernelContext_277)->params_0 = params_106;
    (&kernelContext_277)->atom_0 = atom_106;
    (&kernelContext_277)->work_0 = work_106;
    (&kernelContext_277)->sort_0 = sort_106;
    (&kernelContext_277)->loads_0 = loads_106;
    (&kernelContext_277)->frames_0 = frames_106;
    (&kernelContext_277)->bodies_0 = bodies_106;
    (&kernelContext_277)->chunks_0 = chunks_106;
    (&kernelContext_277)->manifolds_0 = manifolds_106;
    (&kernelContext_277)->bonds_0 = bonds_107;
    (&kernelContext_277)->args_0 = args_106;
    (&kernelContext_277)->info_0 = info_106;
    (&kernelContext_277)->scan_0 = scan_106;
    (&kernelContext_277)->parts_0 = parts_106;
    (&kernelContext_277)->colliders_0 = colliders_106;
    (&kernelContext_277)->collider_info_0 = collider_info_106;
    (&kernelContext_277)->view_chunks_0 = view_chunks_106;
    (&kernelContext_277)->view_0 = view_106;
    (&kernelContext_277)->objects_0 = objects_106;
    (&kernelContext_277)->shot_bodies_0 = shot_bodies_106;
    (&kernelContext_277)->lines_0 = lines_106;
    (&kernelContext_277)->geometry_0 = geometry_106;
    (&kernelContext_277)->shots_0 = shots_106;
    (&kernelContext_277)->lp_0 = lp_106;
    (&kernelContext_277)->ext_0 = ext_109;
    (&kernelContext_277)->engine_contacts_0 = engine_contacts_106;
    (&kernelContext_277)->crush_0 = crush_106;
    (&kernelContext_277)->crush_rw_0 = crush_rw_106;
    (&kernelContext_277)->crush_tab_0 = crush_tab_106;
    threadgroup array<uint, int(1024)> g_scan_106;
    (&kernelContext_277)->g_scan_0 = &g_scan_106;
    threadgroup array<float, int(64)> g_il_best_106;
    (&kernelContext_277)->g_il_best_0 = &g_il_best_106;
    threadgroup array<float, int(256)> g_gi_x_106;
    (&kernelContext_277)->g_gi_x_0 = &g_gi_x_106;
    threadgroup array<float, int(256)> g_gi_m_106;
    (&kernelContext_277)->g_gi_m_0 = &g_gi_m_106;
    threadgroup array<uint, int(1280)> g_gi_lo_106;
    (&kernelContext_277)->g_gi_lo_0 = &g_gi_lo_106;
    threadgroup array<uint, int(1280)> g_gi_hi_106;
    (&kernelContext_277)->g_gi_hi_0 = &g_gi_hi_106;
    uint i_36 = id_99.x;
    uint _S2336 = h_base_0(&kernelContext_277);
    uint _S2337 = atomic_load_explicit((&kernelContext_277)->atom_0+(_S2336 + 8U), memory_order_relaxed);
    if(i_36 >= _S2337)
    {
        return;
    }
    uint _S2338 = h_cut_0(&kernelContext_277);
    uint b_69 = atomic_load_explicit((&kernelContext_277)->atom_0+(_S2338 + i_36), memory_order_relaxed);
    bool _S2339;
    if(b_69 >= ((&kernelContext_277)->params_0->bond_count_0))
    {
        _S2339 = true;
    }
    else
    {
        uint _S2340 = w_alive_0(&kernelContext_277);
        _S2339 = (*((&kernelContext_277)->work_0+(_S2340 + b_69))) == 0U;
    }
    if(_S2339)
    {
        return;
    }
    uint _S2341 = w_alive_0(&kernelContext_277);
    *((&kernelContext_277)->work_0+(_S2341 + b_69)) = 0U;
    uint _S2342 = a_dirty_0(&kernelContext_277);
    uint _S2343 = body_of_0((uint4(*((&kernelContext_277)->bonds_0+b_69)) ).x, &kernelContext_277);
    uint _S2344 = atomic_fetch_or_explicit((&kernelContext_277)->atom_0+(_S2342 + _S2343), 1U, memory_order_relaxed);
    uint _S2345 = a_counters_1(&kernelContext_277);
    uint _S2346 = atomic_fetch_add_explicit((&kernelContext_277)->atom_0+_S2345, 1U, memory_order_relaxed);
    uint _S2347 = atomic_fetch_add_explicit((&kernelContext_277)->atom_0+(_S2345 + 1U), 1U, memory_order_relaxed);
    event_broken_0(b_69, &kernelContext_277);
    uint _S2348 = atomic_fetch_add_explicit((&kernelContext_277)->atom_0+(_S2336 + 9U), 1U, memory_order_relaxed);
    return;
}

[[kernel]] void fr_host_park(uint3 id_100 [[thread_position_in_grid]], FractureParams_0 constant* params_107 [[buffer(0)]], atomic<uint> device* atom_107 [[buffer(5)]], uint device* work_107 [[buffer(4)]], uint device* sort_107 [[buffer(11)]], packed_float4 device* loads_107 [[buffer(12)]], packed_float4 device* frames_107 [[buffer(6)]], packed_float4 device* bodies_107 [[buffer(7)]], packed_float4 device* chunks_107 [[buffer(1)]], Record_natural_0 device* manifolds_107 [[buffer(10)]], packed_uint4 device* bonds_108 [[buffer(2)]], uint device* args_107 [[buffer(13)]], uint device* info_107 [[buffer(15)]], ScanParams_0 constant* scan_107 [[buffer(14)]], packed_float4 device* parts_107 [[buffer(3)]], packed_float4 device* colliders_107 [[buffer(8)]], packed_uint4 device* collider_info_107 [[buffer(9)]], packed_float4 device* view_chunks_107 [[buffer(17)]], ViewParams_0 constant* view_107 [[buffer(16)]], packed_float4 device* objects_107 [[buffer(18)]], uint device* shot_bodies_107 [[buffer(20)]], float device* lines_107 [[buffer(19)]], packed_float4 device* geometry_107 [[buffer(21)]], packed_float4 device* shots_107 [[buffer(22)]], packed_float4 device* lp_107 [[buffer(24)]], packed_float4 device* ext_110 [[buffer(23)]], packed_float4 device* engine_contacts_107 [[buffer(25)]], CrushParams_0 constant* crush_107 [[buffer(28)]], packed_float4 device* crush_rw_107 [[buffer(27)]], packed_float4 device* crush_tab_107 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_278;
    (&kernelContext_278)->params_0 = params_107;
    (&kernelContext_278)->atom_0 = atom_107;
    (&kernelContext_278)->work_0 = work_107;
    (&kernelContext_278)->sort_0 = sort_107;
    (&kernelContext_278)->loads_0 = loads_107;
    (&kernelContext_278)->frames_0 = frames_107;
    (&kernelContext_278)->bodies_0 = bodies_107;
    (&kernelContext_278)->chunks_0 = chunks_107;
    (&kernelContext_278)->manifolds_0 = manifolds_107;
    (&kernelContext_278)->bonds_0 = bonds_108;
    (&kernelContext_278)->args_0 = args_107;
    (&kernelContext_278)->info_0 = info_107;
    (&kernelContext_278)->scan_0 = scan_107;
    (&kernelContext_278)->parts_0 = parts_107;
    (&kernelContext_278)->colliders_0 = colliders_107;
    (&kernelContext_278)->collider_info_0 = collider_info_107;
    (&kernelContext_278)->view_chunks_0 = view_chunks_107;
    (&kernelContext_278)->view_0 = view_107;
    (&kernelContext_278)->objects_0 = objects_107;
    (&kernelContext_278)->shot_bodies_0 = shot_bodies_107;
    (&kernelContext_278)->lines_0 = lines_107;
    (&kernelContext_278)->geometry_0 = geometry_107;
    (&kernelContext_278)->shots_0 = shots_107;
    (&kernelContext_278)->lp_0 = lp_107;
    (&kernelContext_278)->ext_0 = ext_110;
    (&kernelContext_278)->engine_contacts_0 = engine_contacts_107;
    (&kernelContext_278)->crush_0 = crush_107;
    (&kernelContext_278)->crush_rw_0 = crush_rw_107;
    (&kernelContext_278)->crush_tab_0 = crush_tab_107;
    threadgroup array<uint, int(1024)> g_scan_107;
    (&kernelContext_278)->g_scan_0 = &g_scan_107;
    threadgroup array<float, int(64)> g_il_best_107;
    (&kernelContext_278)->g_il_best_0 = &g_il_best_107;
    threadgroup array<float, int(256)> g_gi_x_107;
    (&kernelContext_278)->g_gi_x_0 = &g_gi_x_107;
    threadgroup array<float, int(256)> g_gi_m_107;
    (&kernelContext_278)->g_gi_m_0 = &g_gi_m_107;
    threadgroup array<uint, int(1280)> g_gi_lo_107;
    (&kernelContext_278)->g_gi_lo_0 = &g_gi_lo_107;
    threadgroup array<uint, int(1280)> g_gi_hi_107;
    (&kernelContext_278)->g_gi_hi_0 = &g_gi_hi_107;
    uint i_37 = id_100.x;
    uint _S2349 = h_base_0(&kernelContext_278);
    uint _S2350 = atomic_load_explicit((&kernelContext_278)->atom_0+_S2349, memory_order_relaxed);
    if(i_37 >= _S2350)
    {
        return;
    }
    uint _S2351 = h_removed_0(&kernelContext_278);
    uint c_33 = atomic_load_explicit((&kernelContext_278)->atom_0+(_S2351 + i_37), memory_order_relaxed);
    bool _S2352 = live_0(c_33, &kernelContext_278);
    if(!_S2352)
    {
        return;
    }
    uint _S2353 = body_of_0(c_33, &kernelContext_278);
    Quat_0 orientation_2 = quat_of_0(float4(*((&kernelContext_278)->bodies_0+(7U * _S2353 + 1U))) );
    float _S2354 = h_float_0(_S2349 + 4U, &kernelContext_278);
    float _S2355 = float(_S2353 % 1024U) * _S2354;
    float _S2356 = h_float_0(_S2349 + 3U, &kernelContext_278);
    float3 park_1 = float3(_S2355, _S2356, float(_S2353 / 1024U) * _S2354);
    float3 _S2357 = float3(0.0f) ;
    thread Quat_0 _S2358 = orientation_2;
    write_body_0(_S2353, park_1, 0.0f, &_S2358, _S2357, 0U, _S2357, _S2357, &kernelContext_278);
    uint _S2359 = atomic_fetch_add_explicit((&kernelContext_278)->atom_0+(_S2349 + 6U), 1U, memory_order_relaxed);
    return;
}

void h_add64_0(uint at_33, float value_5, float scale_14, KernelContext_0 thread* kernelContext_279)
{
    float x_12 = round(value_5 * scale_14);
    if(!((abs(x_12)) < 1.073741824e+09f))
    {
        uint _S2360 = h_base_0(kernelContext_279);
        uint _S2361 = atomic_fetch_or_explicit(kernelContext_279->atom_0+(_S2360 + 7U), 1U, memory_order_relaxed);
        return;
    }
    int v_25 = int(x_12);
    uint lo_10 = (as_type<uint>((v_25)));
    uint old_2 = atomic_fetch_add_explicit(kernelContext_279->atom_0+at_33, lo_10, memory_order_relaxed);
    uint carry_2;
    if((old_2 + lo_10) < old_2)
    {
        carry_2 = 1U;
    }
    else
    {
        carry_2 = 0U;
    }
    uint _S2362;
    if(v_25 < int(0))
    {
        _S2362 = 4294967295U;
    }
    else
    {
        _S2362 = 0U;
    }
    uint hi_10 = _S2362 + carry_2;
    if(hi_10 != 0U)
    {
        uint _S2363 = atomic_fetch_add_explicit(kernelContext_279->atom_0+(at_33 + 1U), hi_10, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_host_sum(uint3 id_101 [[thread_position_in_grid]], FractureParams_0 constant* params_108 [[buffer(0)]], atomic<uint> device* atom_108 [[buffer(5)]], uint device* work_108 [[buffer(4)]], uint device* sort_108 [[buffer(11)]], packed_float4 device* loads_108 [[buffer(12)]], packed_float4 device* frames_108 [[buffer(6)]], packed_float4 device* bodies_108 [[buffer(7)]], packed_float4 device* chunks_108 [[buffer(1)]], Record_natural_0 device* manifolds_108 [[buffer(10)]], packed_uint4 device* bonds_109 [[buffer(2)]], uint device* args_108 [[buffer(13)]], uint device* info_108 [[buffer(15)]], ScanParams_0 constant* scan_108 [[buffer(14)]], packed_float4 device* parts_108 [[buffer(3)]], packed_float4 device* colliders_108 [[buffer(8)]], packed_uint4 device* collider_info_108 [[buffer(9)]], packed_float4 device* view_chunks_108 [[buffer(17)]], ViewParams_0 constant* view_108 [[buffer(16)]], packed_float4 device* objects_108 [[buffer(18)]], uint device* shot_bodies_108 [[buffer(20)]], float device* lines_108 [[buffer(19)]], packed_float4 device* geometry_108 [[buffer(21)]], packed_float4 device* shots_108 [[buffer(22)]], packed_float4 device* lp_108 [[buffer(24)]], packed_float4 device* ext_111 [[buffer(23)]], packed_float4 device* engine_contacts_108 [[buffer(25)]], CrushParams_0 constant* crush_108 [[buffer(28)]], packed_float4 device* crush_rw_108 [[buffer(27)]], packed_float4 device* crush_tab_108 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_280;
    (&kernelContext_280)->params_0 = params_108;
    (&kernelContext_280)->atom_0 = atom_108;
    (&kernelContext_280)->work_0 = work_108;
    (&kernelContext_280)->sort_0 = sort_108;
    (&kernelContext_280)->loads_0 = loads_108;
    (&kernelContext_280)->frames_0 = frames_108;
    (&kernelContext_280)->bodies_0 = bodies_108;
    (&kernelContext_280)->chunks_0 = chunks_108;
    (&kernelContext_280)->manifolds_0 = manifolds_108;
    (&kernelContext_280)->bonds_0 = bonds_109;
    (&kernelContext_280)->args_0 = args_108;
    (&kernelContext_280)->info_0 = info_108;
    (&kernelContext_280)->scan_0 = scan_108;
    (&kernelContext_280)->parts_0 = parts_108;
    (&kernelContext_280)->colliders_0 = colliders_108;
    (&kernelContext_280)->collider_info_0 = collider_info_108;
    (&kernelContext_280)->view_chunks_0 = view_chunks_108;
    (&kernelContext_280)->view_0 = view_108;
    (&kernelContext_280)->objects_0 = objects_108;
    (&kernelContext_280)->shot_bodies_0 = shot_bodies_108;
    (&kernelContext_280)->lines_0 = lines_108;
    (&kernelContext_280)->geometry_0 = geometry_108;
    (&kernelContext_280)->shots_0 = shots_108;
    (&kernelContext_280)->lp_0 = lp_108;
    (&kernelContext_280)->ext_0 = ext_111;
    (&kernelContext_280)->engine_contacts_0 = engine_contacts_108;
    (&kernelContext_280)->crush_0 = crush_108;
    (&kernelContext_280)->crush_rw_0 = crush_rw_108;
    (&kernelContext_280)->crush_tab_0 = crush_tab_108;
    threadgroup array<uint, int(1024)> g_scan_108;
    (&kernelContext_280)->g_scan_0 = &g_scan_108;
    threadgroup array<float, int(64)> g_il_best_108;
    (&kernelContext_280)->g_il_best_0 = &g_il_best_108;
    threadgroup array<float, int(256)> g_gi_x_108;
    (&kernelContext_280)->g_gi_x_0 = &g_gi_x_108;
    threadgroup array<float, int(256)> g_gi_m_108;
    (&kernelContext_280)->g_gi_m_0 = &g_gi_m_108;
    threadgroup array<uint, int(1280)> g_gi_lo_108;
    (&kernelContext_280)->g_gi_lo_0 = &g_gi_lo_108;
    threadgroup array<uint, int(1280)> g_gi_hi_108;
    (&kernelContext_280)->g_gi_hi_0 = &g_gi_hi_108;
    uint k_93 = id_101.x;
    bool _S2364 = live_0(k_93, &kernelContext_280);
    if(!_S2364)
    {
        return;
    }
    uint _S2365 = h_loads_0(&kernelContext_280);
    uint at_34 = _S2365 + 8U * k_93;
    float3 _S2366 = h_load_0(at_34, &kernelContext_280);
    float3 _S2367 = h_load_0(at_34 + 4U, &kernelContext_280);
    float3 _S2368 = float3(0.0f) ;
    bool _S2369;
    if(all(_S2366 == _S2368))
    {
        _S2369 = all(_S2367 == _S2368);
    }
    else
    {
        _S2369 = false;
    }
    if(_S2369)
    {
        return;
    }
    uint _S2370 = body_of_0(k_93, &kernelContext_280);
    uint b_70 = 7U * _S2370;
    if(!(((float4(*((&kernelContext_280)->bodies_0+b_70)) ).w) > 0.0f))
    {
        return;
    }
    thread Quat_0 q_42;
    thread float3 origin_16;
    structure_pose_0(_S2370, b_70, &q_42, &origin_16, &kernelContext_280);
    float3 _S2371 = (float4(*((&kernelContext_280)->chunks_0+4U * k_93)) ).xyz;
    thread Quat_0 _S2372 = q_42;
    float3 _S2373 = rotate_0(&_S2372, _S2371);
    float3 _S2374 = cross(origin_16 + _S2373 - from_rubble_0((float4(*((&kernelContext_280)->bodies_0+b_70)) ).xyz), _S2366) + _S2367;
    uint _S2375 = h_base_0(&kernelContext_280);
    float _S2376 = h_float_0(_S2375 + 5U, &kernelContext_280);
    uint _S2377 = h_sums_0(&kernelContext_280);
    uint _S2378 = _S2377 + 12U * _S2370;
    uint a_18 = 0U;
    for(;;)
    {
        if(a_18 < 3U)
        {
        }
        else
        {
            break;
        }
        uint _S2379 = 2U * a_18;
        h_add64_0(_S2378 + _S2379, _S2366[a_18], _S2376, &kernelContext_280);
        h_add64_0(_S2378 + 6U + _S2379, _S2374[a_18], _S2376, &kernelContext_280);
        a_18 = a_18 + 1U;
    }
    return;
}

float h_read64_0(uint at_35, float scale_15, KernelContext_0 thread* kernelContext_281)
{
    uint _S2380 = atomic_load_explicit(kernelContext_281->atom_0+(at_35 + 1U), memory_order_relaxed);
    int hi_11 = (as_type<int>((_S2380)));
    uint lo_11 = atomic_load_explicit(kernelContext_281->atom_0+at_35, memory_order_relaxed);
    return (float(hi_11) * 4.294967296e+09f + float(lo_11)) / scale_15;
}

[[kernel]] void fr_host_apply(uint3 id_102 [[thread_position_in_grid]], FractureParams_0 constant* params_109 [[buffer(0)]], atomic<uint> device* atom_109 [[buffer(5)]], uint device* work_109 [[buffer(4)]], uint device* sort_109 [[buffer(11)]], packed_float4 device* loads_109 [[buffer(12)]], packed_float4 device* frames_109 [[buffer(6)]], packed_float4 device* bodies_109 [[buffer(7)]], packed_float4 device* chunks_109 [[buffer(1)]], Record_natural_0 device* manifolds_109 [[buffer(10)]], packed_uint4 device* bonds_110 [[buffer(2)]], uint device* args_109 [[buffer(13)]], uint device* info_109 [[buffer(15)]], ScanParams_0 constant* scan_109 [[buffer(14)]], packed_float4 device* parts_109 [[buffer(3)]], packed_float4 device* colliders_109 [[buffer(8)]], packed_uint4 device* collider_info_109 [[buffer(9)]], packed_float4 device* view_chunks_109 [[buffer(17)]], ViewParams_0 constant* view_109 [[buffer(16)]], packed_float4 device* objects_109 [[buffer(18)]], uint device* shot_bodies_109 [[buffer(20)]], float device* lines_109 [[buffer(19)]], packed_float4 device* geometry_109 [[buffer(21)]], packed_float4 device* shots_109 [[buffer(22)]], packed_float4 device* lp_109 [[buffer(24)]], packed_float4 device* ext_112 [[buffer(23)]], packed_float4 device* engine_contacts_109 [[buffer(25)]], CrushParams_0 constant* crush_109 [[buffer(28)]], packed_float4 device* crush_rw_109 [[buffer(27)]], packed_float4 device* crush_tab_109 [[buffer(26)]])
{
    thread KernelContext_0 kernelContext_282;
    (&kernelContext_282)->params_0 = params_109;
    (&kernelContext_282)->atom_0 = atom_109;
    (&kernelContext_282)->work_0 = work_109;
    (&kernelContext_282)->sort_0 = sort_109;
    (&kernelContext_282)->loads_0 = loads_109;
    (&kernelContext_282)->frames_0 = frames_109;
    (&kernelContext_282)->bodies_0 = bodies_109;
    (&kernelContext_282)->chunks_0 = chunks_109;
    (&kernelContext_282)->manifolds_0 = manifolds_109;
    (&kernelContext_282)->bonds_0 = bonds_110;
    (&kernelContext_282)->args_0 = args_109;
    (&kernelContext_282)->info_0 = info_109;
    (&kernelContext_282)->scan_0 = scan_109;
    (&kernelContext_282)->parts_0 = parts_109;
    (&kernelContext_282)->colliders_0 = colliders_109;
    (&kernelContext_282)->collider_info_0 = collider_info_109;
    (&kernelContext_282)->view_chunks_0 = view_chunks_109;
    (&kernelContext_282)->view_0 = view_109;
    (&kernelContext_282)->objects_0 = objects_109;
    (&kernelContext_282)->shot_bodies_0 = shot_bodies_109;
    (&kernelContext_282)->lines_0 = lines_109;
    (&kernelContext_282)->geometry_0 = geometry_109;
    (&kernelContext_282)->shots_0 = shots_109;
    (&kernelContext_282)->lp_0 = lp_109;
    (&kernelContext_282)->ext_0 = ext_112;
    (&kernelContext_282)->engine_contacts_0 = engine_contacts_109;
    (&kernelContext_282)->crush_0 = crush_109;
    (&kernelContext_282)->crush_rw_0 = crush_rw_109;
    (&kernelContext_282)->crush_tab_0 = crush_tab_109;
    threadgroup array<uint, int(1024)> g_scan_109;
    (&kernelContext_282)->g_scan_0 = &g_scan_109;
    threadgroup array<float, int(64)> g_il_best_109;
    (&kernelContext_282)->g_il_best_0 = &g_il_best_109;
    threadgroup array<float, int(256)> g_gi_x_109;
    (&kernelContext_282)->g_gi_x_0 = &g_gi_x_109;
    threadgroup array<float, int(256)> g_gi_m_109;
    (&kernelContext_282)->g_gi_m_0 = &g_gi_m_109;
    threadgroup array<uint, int(1280)> g_gi_lo_109;
    (&kernelContext_282)->g_gi_lo_0 = &g_gi_lo_109;
    threadgroup array<uint, int(1280)> g_gi_hi_109;
    (&kernelContext_282)->g_gi_hi_0 = &g_gi_hi_109;
    uint slot_10 = id_102.x;
    if(slot_10 >= (params_109->body_count_0))
    {
        return;
    }
    uint _S2381 = h_sums_0(&kernelContext_282);
    uint s_49 = _S2381 + 12U * slot_10;
    uint _S2382 = h_base_0(&kernelContext_282);
    float _S2383 = h_float_0(_S2382 + 5U, &kernelContext_282);
    float _S2384 = h_read64_0(s_49, _S2383, &kernelContext_282);
    float _S2385 = h_read64_0(s_49 + 2U, _S2383, &kernelContext_282);
    float _S2386 = h_read64_0(s_49 + 4U, _S2383, &kernelContext_282);
    float3 f_20 = float3(_S2384, _S2385, _S2386);
    float _S2387 = h_read64_0(s_49 + 6U, _S2383, &kernelContext_282);
    float _S2388 = h_read64_0(s_49 + 8U, _S2383, &kernelContext_282);
    float _S2389 = h_read64_0(s_49 + 10U, _S2383, &kernelContext_282);
    float3 t_21 = float3(_S2387, _S2388, _S2389);
    uint w_18 = 0U;
    for(;;)
    {
        if(w_18 < 12U)
        {
        }
        else
        {
            break;
        }
        atomic_store_explicit((&kernelContext_282)->atom_0+(s_49 + w_18), 0U, memory_order_relaxed);
        w_18 = w_18 + 1U;
    }
    float3 _S2390 = float3(0.0f) ;
    bool _S2391;
    if(all(f_20 == _S2390))
    {
        _S2391 = all(t_21 == _S2390);
    }
    else
    {
        _S2391 = false;
    }
    if(_S2391)
    {
        return;
    }
    uint b_71 = 7U * slot_10;
    float _S2392 = (float4(*((&kernelContext_282)->bodies_0+b_71)) ).w;
    if(!(_S2392 > 0.0f))
    {
        return;
    }
    Quat_0 q_43 = quat_of_0(float4(*((&kernelContext_282)->bodies_0+(b_71 + 1U))) );
    float4 _S2393 = float4(*((&kernelContext_282)->bodies_0+(b_71 + 2U))) ;
    float4 _S2394 = float4(*((&kernelContext_282)->bodies_0+(b_71 + 4U))) ;
    float dt_4 = (&kernelContext_282)->params_0->dt_0;
    float3 tr_0 = to_rubble_0(t_21);
    float3 _S2395 = (float4(*((&kernelContext_282)->bodies_0+(b_71 + 3U))) ).xyz + to_rubble_0(f_20) * float3((_S2392 * (&kernelContext_282)->params_0->dt_0)) ;
    float3 _S2396 = _S2394.xyz;
    float3 _S2397 = _S2393.xyz;
    thread Quat_0 _S2398 = q_43;
    float3 _S2399 = inverse_rotate_0(&_S2398, tr_0);
    float3 _S2400 = _S2397 * _S2399;
    thread Quat_0 _S2401 = q_43;
    float3 _S2402 = rotate_0(&_S2401, _S2400);
    float3 _S2403 = _S2396 + _S2402 * float3(dt_4) ;
    uint _S2404 = ((as_type<uint>((_S2393.w))) & 4294967291U) | 8U;
    uint region_11 = 0U;
    for(;;)
    {
        if(region_11 < 2U)
        {
        }
        else
        {
            break;
        }
        uint r_39 = 7U * (slot_10 + region_11 * (&kernelContext_282)->params_0->max_bodies_0);
        *((&kernelContext_282)->bodies_0+(r_39 + 2U)) = packed_float4(float4(_S2397, (as_type<float>((_S2404))))) ;
        *((&kernelContext_282)->bodies_0+(r_39 + 3U)) = packed_float4(float4(_S2395, 0.0f)) ;
        *((&kernelContext_282)->bodies_0+(r_39 + 4U)) = packed_float4(float4(_S2403, _S2394.w)) ;
        region_11 = region_11 + 1U;
    }
    return;
}

