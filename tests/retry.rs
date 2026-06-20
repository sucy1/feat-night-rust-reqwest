#![cfg(not(target_arch = "wasm32"))]
#![cfg(not(feature = "rustls-no-provider"))]
mod support;
use support::server;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[tokio::test]
async fn retries_apply_in_scope() {
    let _ = env_logger::try_init();
    let cnt = Arc::new(AtomicUsize::new(0));
    let cnt_handle = cnt.clone();
    let server = server::http(move |_req| {
        let cnt = cnt_handle.clone();
        async move {
            if cnt.fetch_add(1, Ordering::Relaxed) == 0 {
                // first req is bad
                http::Response::builder()
                    .status(http::StatusCode::SERVICE_UNAVAILABLE)
                    .body(Default::default())
                    .unwrap()
            } else {
                http::Response::default()
            }
        }
    });

    let scope = server.addr().ip().to_string();
    let retries = reqwest::retry::for_host(scope).classify_fn(|req_rep| {
        if req_rep.status() == Some(http::StatusCode::SERVICE_UNAVAILABLE) {
            req_rep.retryable()
        } else {
            req_rep.success()
        }
    });

    let url = format!("http://{}", server.addr());
    let resp = reqwest::Client::builder()
        .retry(retries)
        .build()
        .unwrap()
        .get(url)
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), 200);
}

#[cfg(feature = "http2")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_retries_have_a_limit() {
    let _ = env_logger::try_init();

    let server = server::http_with_config(
        move |req| async move {
            assert_eq!(req.version(), http::Version::HTTP_2);
            // refused forever
            Err(h2::Error::from(h2::Reason::REFUSED_STREAM))
        },
        |_| {},
    );

    let client = reqwest::Client::builder()
        .http2_prior_knowledge()
        .build()
        .unwrap();

    let url = format!("http://{}", server.addr());

    let _err = client.get(url).send().await.unwrap_err();
}

// NOTE: using the default "current_thread" runtime here would cause the test to
// fail, because the only thread would block until `panic_rx` receives a
// notification while the client needs to be driven to get the graceful shutdown
// done.
#[cfg(feature = "http2")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn highly_concurrent_requests_to_http2_server_with_low_max_concurrent_streams() {
    let client = reqwest::Client::builder()
        .http2_prior_knowledge()
        .build()
        .unwrap();

    let server = server::http_with_config(
        move |req| async move {
            assert_eq!(req.version(), http::Version::HTTP_2);
            Ok::<_, std::convert::Infallible>(http::Response::default())
        },
        |builder| {
            builder.http2().max_concurrent_streams(1);
        },
    );

    let url = format!("http://{}", server.addr());

    let futs = (0..100).map(|_| {
        let client = client.clone();
        let url = url.clone();
        async move {
            let res = client.get(&url).send().await.unwrap();
            assert_eq!(res.status(), reqwest::StatusCode::OK);
        }
    });
    futures_util::future::join_all(futs).await;
}

#[cfg(feature = "http2")]
#[tokio::test]
async fn highly_concurrent_requests_to_slow_http2_server_with_low_max_concurrent_streams() {
    use support::delay_server;

    let client = reqwest::Client::builder()
        .http2_prior_knowledge()
        .build()
        .unwrap();

    let server = delay_server::Server::new(
        move |req| async move {
            assert_eq!(req.version(), http::Version::HTTP_2);
            http::Response::default()
        },
        |http| {
            http.http2().max_concurrent_streams(1);
        },
        std::time::Duration::from_secs(2),
    )
    .await;

    let url = format!("http://{}", server.addr());

    let futs = (0..100).map(|_| {
        let client = client.clone();
        let url = url.clone();
        async move {
            let res = client.get(&url).send().await.unwrap();
            assert_eq!(res.status(), reqwest::StatusCode::OK);
        }
    });
    futures_util::future::join_all(futs).await;

    server.shutdown().await;
}

#[tokio::test]
async fn retry_client_success_after_retries() {
    let _ = env_logger::try_init();
    let cnt = Arc::new(AtomicUsize::new(0));
    let cnt_handle = cnt.clone();
    let server = server::http(move |_req| {
        let cnt = cnt_handle.clone();
        async move {
            let attempt = cnt.fetch_add(1, Ordering::Relaxed);
            if attempt < 2 {
                http::Response::builder()
                    .status(http::StatusCode::SERVICE_UNAVAILABLE)
                    .body(Default::default())
                    .unwrap()
            } else {
                http::Response::default()
            }
        }
    });

    let client = reqwest::Client::new();
    let retry_client = reqwest::retry::RetryClient::new(client, 3);

    let url = format!("http://{}", server.addr());
    let req = retry_client.inner().get(&url).build().unwrap();
    let resp = retry_client.execute(req).await.unwrap();

    assert_eq!(resp.status(), 200);
    assert_eq!(cnt.load(Ordering::Relaxed), 3);
}

#[tokio::test]
async fn retry_client_exceeds_max_retries() {
    let _ = env_logger::try_init();
    let cnt = Arc::new(AtomicUsize::new(0));
    let cnt_handle = cnt.clone();
    let server = server::http(move |_req| {
        let cnt = cnt_handle.clone();
        async move {
            cnt.fetch_add(1, Ordering::Relaxed);
            http::Response::builder()
                .status(http::StatusCode::BAD_GATEWAY)
                .body(Default::default())
                .unwrap()
        }
    });

    let client = reqwest::Client::new();
    let retry_client = reqwest::retry::RetryClient::new(client, 2);

    let url = format!("http://{}", server.addr());
    let req = retry_client.inner().get(&url).build().unwrap();
    let err = retry_client.execute(req).await.unwrap_err();

    assert!(err.is_max_retries_exceeded());
    assert_eq!(cnt.load(Ordering::Relaxed), 3);
}

#[tokio::test]
async fn retry_client_non_retryable_error() {
    let _ = env_logger::try_init();
    let cnt = Arc::new(AtomicUsize::new(0));
    let cnt_handle = cnt.clone();
    let server = server::http(move |_req| {
        let cnt = cnt_handle.clone();
        async move {
            cnt.fetch_add(1, Ordering::Relaxed);
            http::Response::builder()
                .status(http::StatusCode::NOT_FOUND)
                .body(Default::default())
                .unwrap()
        }
    });

    let client = reqwest::Client::new();
    let retry_client = reqwest::retry::RetryClient::new(client, 3);

    let url = format!("http://{}", server.addr());
    let req = retry_client.inner().get(&url).build().unwrap();
    let resp = retry_client.execute(req).await.unwrap();

    assert_eq!(resp.status(), 404);
    assert_eq!(cnt.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn retry_client_too_many_requests_retryable() {
    let _ = env_logger::try_init();
    let cnt = Arc::new(AtomicUsize::new(0));
    let cnt_handle = cnt.clone();
    let server = server::http(move |_req| {
        let cnt = cnt_handle.clone();
        async move {
            if cnt.fetch_add(1, Ordering::Relaxed) == 0 {
                http::Response::builder()
                    .status(http::StatusCode::TOO_MANY_REQUESTS)
                    .body(Default::default())
                    .unwrap()
            } else {
                http::Response::default()
            }
        }
    });

    let client = reqwest::Client::new();
    let retry_client = reqwest::retry::RetryClient::new(client, 2);

    let url = format!("http://{}", server.addr());
    let req = retry_client.inner().get(&url).build().unwrap();
    let resp = retry_client.execute(req).await.unwrap();

    assert_eq!(resp.status(), 200);
    assert_eq!(cnt.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn retry_client_gateway_timeout_retryable() {
    let _ = env_logger::try_init();
    let cnt = Arc::new(AtomicUsize::new(0));
    let cnt_handle = cnt.clone();
    let server = server::http(move |_req| {
        let cnt = cnt_handle.clone();
        async move {
            if cnt.fetch_add(1, Ordering::Relaxed) == 0 {
                http::Response::builder()
                    .status(http::StatusCode::GATEWAY_TIMEOUT)
                    .body(Default::default())
                    .unwrap()
            } else {
                http::Response::default()
            }
        }
    });

    let client = reqwest::Client::new();
    let retry_client = reqwest::retry::RetryClient::new(client, 2);

    let url = format!("http://{}", server.addr());
    let req = retry_client.inner().get(&url).build().unwrap();
    let resp = retry_client.execute(req).await.unwrap();

    assert_eq!(resp.status(), 200);
    assert_eq!(cnt.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn retry_client_client_error_not_retried() {
    let _ = env_logger::try_init();
    let cnt = Arc::new(AtomicUsize::new(0));
    let cnt_handle = cnt.clone();
    let server = server::http(move |_req| {
        let cnt = cnt_handle.clone();
        async move {
            cnt.fetch_add(1, Ordering::Relaxed);
            http::Response::builder()
                .status(http::StatusCode::BAD_REQUEST)
                .body(Default::default())
                .unwrap()
        }
    });

    let client = reqwest::Client::new();
    let retry_client = reqwest::retry::RetryClient::new(client, 3);

    let url = format!("http://{}", server.addr());
    let req = retry_client.inner().get(&url).build().unwrap();
    let resp = retry_client.execute(req).await.unwrap();

    assert_eq!(resp.status(), 400);
    assert_eq!(cnt.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn retry_client_builder_custom_initial_delay() {
    let _ = env_logger::try_init();
    let cnt = Arc::new(AtomicUsize::new(0));
    let cnt_handle = cnt.clone();
    let server = server::http(move |_req| {
        let cnt = cnt_handle.clone();
        async move {
            if cnt.fetch_add(1, Ordering::Relaxed) == 0 {
                http::Response::builder()
                    .status(http::StatusCode::SERVICE_UNAVAILABLE)
                    .body(Default::default())
                    .unwrap()
            } else {
                http::Response::default()
            }
        }
    });

    let client = reqwest::Client::new();
    let retry_client = reqwest::retry::RetryClient::builder(client)
        .max_retries(2)
        .initial_delay(Duration::from_millis(50))
        .build();

    assert_eq!(retry_client.max_retries(), 2);
    assert_eq!(retry_client.initial_delay(), Duration::from_millis(50));
    assert_eq!(retry_client.max_delay(), Duration::from_secs(60));
    assert!(!retry_client.jitter());

    let url = format!("http://{}", server.addr());
    let req = retry_client.inner().get(&url).build().unwrap();
    let resp = retry_client.execute(req).await.unwrap();

    assert_eq!(resp.status(), 200);
    assert_eq!(cnt.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn retry_client_builder_with_jitter() {
    let _ = env_logger::try_init();
    let cnt = Arc::new(AtomicUsize::new(0));
    let cnt_handle = cnt.clone();
    let server = server::http(move |_req| {
        let cnt = cnt_handle.clone();
        async move {
            if cnt.fetch_add(1, Ordering::Relaxed) == 0 {
                http::Response::builder()
                    .status(http::StatusCode::SERVICE_UNAVAILABLE)
                    .body(Default::default())
                    .unwrap()
            } else {
                http::Response::default()
            }
        }
    });

    let client = reqwest::Client::new();
    let retry_client = reqwest::retry::RetryClient::builder(client)
        .max_retries(2)
        .initial_delay(Duration::from_millis(100))
        .jitter(true)
        .build();

    assert!(retry_client.jitter());

    let url = format!("http://{}", server.addr());
    let req = retry_client.inner().get(&url).build().unwrap();
    let resp = retry_client.execute(req).await.unwrap();

    assert_eq!(resp.status(), 200);
    assert_eq!(cnt.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn retry_client_builder_max_delay_caps_backoff() {
    let _ = env_logger::try_init();
    let cnt = Arc::new(AtomicUsize::new(0));
    let cnt_handle = cnt.clone();
    let server = server::http(move |_req| {
        let cnt = cnt_handle.clone();
        async move {
            if cnt.fetch_add(1, Ordering::Relaxed) < 3 {
                http::Response::builder()
                    .status(http::StatusCode::BAD_GATEWAY)
                    .body(Default::default())
                    .unwrap()
            } else {
                http::Response::default()
            }
        }
    });

    let client = reqwest::Client::new();
    let retry_client = reqwest::retry::RetryClient::builder(client)
        .max_retries(5)
        .initial_delay(Duration::from_millis(50))
        .max_delay(Duration::from_millis(100))
        .build();

    assert_eq!(retry_client.max_delay(), Duration::from_millis(100));

    let url = format!("http://{}", server.addr());
    let req = retry_client.inner().get(&url).build().unwrap();
    let resp = retry_client.execute(req).await.unwrap();

    assert_eq!(resp.status(), 200);
    assert_eq!(cnt.load(Ordering::Relaxed), 4);
}

#[test]
#[should_panic(expected = "initial_delay must be greater than zero")]
fn retry_client_builder_panics_on_zero_initial_delay() {
    let client = reqwest::Client::new();
    let _ = reqwest::retry::RetryClient::builder(client)
        .initial_delay(Duration::ZERO)
        .build();
}

#[test]
#[should_panic(expected = "max_delay")]
fn retry_client_builder_panics_when_max_delay_less_than_initial() {
    let client = reqwest::Client::new();
    let _ = reqwest::retry::RetryClient::builder(client)
        .initial_delay(Duration::from_secs(5))
        .max_delay(Duration::from_secs(1))
        .build();
}

#[test]
fn retry_client_builder_allows_equal_initial_and_max_delay() {
    let client = reqwest::Client::new();
    let rc = reqwest::retry::RetryClient::builder(client)
        .initial_delay(Duration::from_millis(100))
        .max_delay(Duration::from_millis(100))
        .build();
    assert_eq!(rc.initial_delay(), Duration::from_millis(100));
    assert_eq!(rc.max_delay(), Duration::from_millis(100));
}

#[test]
fn retry_client_builder_zero_max_retries_is_allowed() {
    let client = reqwest::Client::new();
    let rc = reqwest::retry::RetryClient::builder(client)
        .max_retries(0)
        .build();
    assert_eq!(rc.max_retries(), 0);
}

#[test]
fn retry_client_new_zero_max_retries_is_allowed() {
    let client = reqwest::Client::new();
    let rc = reqwest::retry::RetryClient::new(client, 0);
    assert_eq!(rc.max_retries(), 0);
}

#[test]
fn retry_client_builder_defaults_are_valid() {
    let client = reqwest::Client::new();
    let rc = reqwest::retry::RetryClient::builder(client).build();
    assert_eq!(rc.max_retries(), 3);
    assert_eq!(rc.initial_delay(), Duration::from_millis(100));
    assert_eq!(rc.max_delay(), Duration::from_secs(60));
    assert!(!rc.jitter());
}
