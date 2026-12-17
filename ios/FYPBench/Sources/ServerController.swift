import Foundation

/// Runs llama.cpp's llama-server inside the app, so the iPhone is benchmarked through
/// exactly the same server code path as the Mac and the Android phone.
///
/// llama_server() blocks until shutdown and keeps global state, so one app launch serves
/// one model. To switch models, relaunch the app (scripts/ios_deploy.sh does this).
final class ServerController: ObservableObject {
    static let port = 8080

    @Published var status = "idle"
    @Published var modelName: String?

    static var documents: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    static var modelsDir: URL { documents.appendingPathComponent("models", isDirectory: true) }

    func availableModels() -> [String] {
        try? FileManager.default.createDirectory(at: Self.modelsDir, withIntermediateDirectories: true)
        let files = (try? FileManager.default.contentsOfDirectory(atPath: Self.modelsDir.path)) ?? []
        return files.filter { $0.hasSuffix(".gguf") }.sorted()
    }

    func start(model: String, contextSize: Int = 4096) {
        guard modelName == nil else { return }
        modelName = model
        status = "loading \(model)"
        let modelPath = Self.modelsDir.appendingPathComponent(model).path
        let logPath = Self.documents.appendingPathComponent("server.log").path
        let args = [
            "llama-server",
            "-m", modelPath,
            "--host", "0.0.0.0",
            "--port", String(Self.port),
            "-c", String(contextSize),
            "--jinja",
            "-ngl", "99",
            "--cache-ram", "0",  // same engine args as the FYP Bench app (make_plan.py ENGINE_ARGS)
            "--log-file", logPath,
        ]
        let thread = Thread { [weak self] in
            var cArgs = args.map { strdup($0) }
            let code = cArgs.withUnsafeMutableBufferPointer { buf in
                fyp_llama_server(Int32(buf.count), buf.baseAddress)
            }
            cArgs.forEach { free($0) }
            DispatchQueue.main.async { self?.status = "server exited (\(code))" }
        }
        thread.stackSize = 8 << 20
        thread.start()
        pollHealth()
    }

    private func pollHealth() {
        let url = URL(string: "http://127.0.0.1:\(Self.port)/health")!
        URLSession.shared.dataTask(with: url) { [weak self] data, _, _ in
            let ok = data.flatMap { String(data: $0, encoding: .utf8) }?.contains("ok") ?? false
            DispatchQueue.main.async {
                if ok {
                    self?.status = "ready"
                } else {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1) { self?.pollHealth() }
                }
            }
        }.resume()
    }
}
