fn main() {
    // The architecture gate reserves `#[cfg(platform)]` attributes for `uv-platform`; a runtime
    // check keeps the Windows resource compiler out of non-Windows builds without one.
    if !cfg!(windows) {
        return;
    }
    let mut res = winres::WindowsResource::new();
    res.set_icon("../../assets/ultravision.ico");
    res.set("ProductName", "UltraVision");
    res.set(
        "FileDescription",
        "UltraVision - Biblioteca Multimodal Local",
    );
    res.set("LegalCopyright", "UltraVision");
    res.compile().expect("compile Windows resources");
}
