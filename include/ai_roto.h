#ifndef AI_ROTO_H
#define AI_ROTO_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

// Global / One-shot API
int ai_roto_init(const char* models_dir);
void ai_roto_stop_propagate(void);

int ai_roto_segment_rgba(
    const float* image_rgba,
    int width,
    int height,
    const float* points_x,
    const float* points_y,
    const int* points_label,
    int num_points,
    uint8_t* out_mask
);

int ai_roto_refine_feather_rgba(
    const float* image_rgba,
    const uint8_t* in_mask,
    int width,
    int height,
    int radius,
    uint8_t* out_mask
);

int ai_roto_save_mask_png(
    const char* file_path,
    const uint8_t* mask_data,
    int width,
    int height
);

int ai_roto_propagate_keyframes(
    const char* input_path,
    const char* keyframes_json,
    const char* output_dir,
    int start_frame,
    int end_frame,
    int use_feather,
    int feather_radius,
    void (*progress_cb)(int current, int total)
);

// Multi-Layer Stateful Session API
void* ai_roto_session_create(const char* models_dir);
void ai_roto_session_destroy(void* session);

int ai_roto_session_add_layer(void* session, const char* name);
void ai_roto_session_remove_layer(void* session, int layer_id);
void ai_roto_session_set_layer_feather(void* session, int layer_id, int use_feather, int radius);

void ai_roto_session_add_point(
    void* session,
    int layer_id,
    int frame_idx,
    float x,
    float y,
    int positive
);

void ai_roto_session_clear_points(void* session, int layer_id, int frame_idx);

int ai_roto_session_step(
    void* session,
    int frame_idx,
    const uint8_t* rgb_data,
    int w,
    int h,
    uint8_t* out_mask,
    int layer_id
);

#ifdef __cplusplus
}
#endif

#endif // AI_ROTO_H
