// The timing marker (engine-webgpu `gpu_marks.rs`, `gpu_replay.rs`): a pass writes its
// timestamps on every platform only when it has work, and this is the least.

[shader("compute")]
[numthreads(1, 1, 1)]
void gpu_mark()
{
}
