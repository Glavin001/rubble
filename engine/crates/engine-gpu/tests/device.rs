//! The device's own work, the same on every platform `RUBBLE_GPU` names: writes, copies,
//! clears and mapping in submission order, and errors caught by a scope.

fn device() -> engine_gpu::Opened {
    engine_gpu::block_on(engine_gpu::open(engine_gpu::Request { label: "device test", ..Default::default() })).unwrap()
}

fn read(o: &engine_gpu::Opened, b: &wgpu::Buffer) -> Vec<u32> {
    let (tx, rx) = std::sync::mpsc::channel();
    b.map_async(wgpu::MapMode::Read, .., move |r| tx.send(r).unwrap());
    o.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    engine_gpu_wait::recv(&rx).unwrap();
    let words = b.get_mapped_range(..).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    b.unmap();
    words
}

fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn writes_copies_and_clears_happen_in_order() {
    let o = device();
    let make = |usage, mapped| o.device.create_buffer(&wgpu::BufferDescriptor { label: Some("words"), size: 32, usage, mapped_at_creation: mapped });
    use wgpu::BufferUsages as U;
    let (a, b) = (make(U::STORAGE | U::COPY_SRC | U::COPY_DST, false), make(U::STORAGE | U::COPY_SRC | U::COPY_DST, true));
    let back = make(U::MAP_READ | U::COPY_DST, false);
    assert_eq!(read(&o, &back), [0; 8], "a new buffer is zero");
    b.get_mapped_range_mut(..).unwrap().copy_from_slice(&words(&[1, 2, 3, 4, 5, 6, 7, 8]));
    b.unmap();
    // What a queue write replaces was read by the submission before it, not after.
    let copy = |from: &wgpu::Buffer, at: u64, to: &wgpu::Buffer, to_at: u64, n: u64| {
        let mut e = o.device.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(from, at, to, to_at, n);
        o.queue.submit([e.finish()]);
    };
    copy(&b, 4, &a, 0, 16);
    o.queue.write_buffer(&b, 4, &words(&[20, 30]));
    copy(&b, 4, &a, 16, 8);
    let mut e = o.device.create_command_encoder(&Default::default());
    e.clear_buffer(&a, 24, Some(4));
    e.copy_buffer_to_buffer(&a, 0, &back, 0, 32);
    o.queue.submit([e.finish()]);
    assert_eq!(read(&o, &back), [2, 3, 4, 5, 20, 30, 0, 0]);
    // A buffer let go while the GPU has yet to use it.
    let mut e = o.device.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(&b, 0, &back, 0, 32);
    drop(b);
    o.queue.submit([e.finish()]);
    assert_eq!(read(&o, &back), [1, 20, 30, 4, 5, 6, 7, 8]);
}

#[test]
fn a_mistake_is_an_error_in_its_scope() {
    let o = device();
    let b = o.device.create_buffer(&wgpu::BufferDescriptor { label: Some("small"), size: 16, usage: wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let scope = o.device.push_error_scope(wgpu::ErrorFilter::Validation);
    o.queue.write_buffer(&b, 8, &[0; 16]);
    let caught = engine_gpu::block_on(scope.pop());
    assert!(caught.is_some(), "a write past the end of a buffer");
    let scope = o.device.push_error_scope(wgpu::ErrorFilter::Validation);
    o.queue.write_buffer(&b, 0, &[0; 16]);
    assert!(engine_gpu::block_on(scope.pop()).is_none());
}

#[test]
fn the_device_is_the_one_asked_for() {
    let o = device();
    println!("{}", engine_gpu::describe(&o.info));
    match engine_gpu::wanted().as_deref() {
        Some("cuda") => assert_eq!(engine_gpu::platform(&o.info), "NVIDIA CUDA"),
        Some("metal") => assert_eq!(engine_gpu::platform(&o.info), "Apple Metal"),
        Some("vulkan") => assert_eq!(engine_gpu::platform(&o.info), "Vulkan"),
        Some("gpu") => assert!(!engine_gpu::software(&o.info)),
        Some("nvidia") => assert!(engine_gpu::nvidia(&o.info) && !engine_gpu::software(&o.info)),
        Some("software") => assert!(engine_gpu::software(&o.info)),
        _ => {}
    }
}
