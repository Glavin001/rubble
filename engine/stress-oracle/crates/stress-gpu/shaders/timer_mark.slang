// The frame timer's marker (`frame_timer.rs`): a pass writes its timestamps on every platform
// only when it has work, and this is the least. What it waits for is in its bind group.

[shader("compute")]
[numthreads(1, 1, 1)]
void timer_mark()
{
}
