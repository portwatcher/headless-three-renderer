use std::sync::Arc;

use super::*;

#[test]
fn dropping_a_frame_with_pending_external_use_retires_its_slot() {
    let renderer = match GpuRenderer::new() {
        Ok(renderer) => Arc::new(renderer),
        Err(error) => {
            eprintln!("skipping GPU pool retirement test: {error}");
            return;
        }
    };
    if !renderer.gpu_output_capabilities().texture_supported {
        return;
    }
    let pool = GpuFramePool::new(
        renderer,
        GpuFramePoolOptions {
            width: 2,
            height: 2,
            capacity: 1,
            format: MediaOutputFormat::Rgba8,
            overflow: OverflowPolicy::Error,
        },
    )
    .expect("create one-slot GPU pool");
    let mut frame = pool
        .render(&RenderScene::default(), &Camera::default())
        .expect("render frame")
        .expect("error overflow never drops");
    assert_ne!(frame.plane_handle(0).expect("borrow plane handle"), 0);

    drop(frame);

    let stats = pool.stats();
    assert_eq!(stats.retired, 1);
    assert_eq!(stats.available, 0);
    assert_eq!(stats.in_flight, 0);
    let error = pool
        .render(&RenderScene::default(), &Camera::default())
        .err()
        .expect("retired slot must never be reacquired");
    assert!(error.to_string().contains("pool is exhausted"));
}

#[test]
fn closing_a_pool_releases_renderer_reference_once_in_flight_leases_end() {
    let renderer = match GpuRenderer::new() {
        Ok(renderer) => Arc::new(renderer),
        Err(error) => {
            eprintln!("skipping GPU pool close release test: {error}");
            return;
        }
    };
    let weak_renderer = Arc::downgrade(&renderer);
    let pool = GpuFramePool::new(
        renderer,
        GpuFramePoolOptions {
            width: 4,
            height: 4,
            capacity: 2,
            format: MediaOutputFormat::Rgba8,
            overflow: OverflowPolicy::Error,
        },
    )
    .expect("create GPU pool");

    let mut frame = pool
        .render(&RenderScene::default(), &Camera::default())
        .expect("render frame")
        .expect("lease frame");
    // Closing while one frame is leased keeps the pool runtime alive until release,
    // then immediately drops the renderer & MediaContext references without waiting
    // for GpuFramePool itself to be dropped.
    pool.close();
    assert!(weak_renderer.upgrade().is_some());
    frame.release().expect("release leased frame");
    assert!(
        weak_renderer.upgrade().is_none(),
        "closing a drained pool must release its GpuRenderer and MediaContext references immediately"
    );
    assert_eq!(pool.stats().closed, true);
    assert_eq!(pool.stats().available, 2);
}
