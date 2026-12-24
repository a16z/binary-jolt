fn main() {
    println!("cargo::rerun-if-env-changed=FAEST_W_MAX");
    println!("cargo::rustc-check-cfg=cfg(faest_w256)");
    if std::env::var("FAEST_W_MAX").as_deref() == Ok("256") {
        println!("cargo::rustc-cfg=faest_w256");
    }
}
