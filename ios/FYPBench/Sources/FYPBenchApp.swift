import SwiftUI

@main
struct FYPBenchApp: App {
    @StateObject private var server = ServerController()
    private let metrics = MetricsServer()

    init() {
        metrics.start()
    }

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(server)
                .onAppear {
                    // A sleeping phone stalls the run; keep the screen on while the app is open.
                    UIApplication.shared.isIdleTimerDisabled = true
                    if let model = Self.launchModel() { server.start(model: model) }
                }
        }
    }

    /// `--model <file.gguf>` passed by `devicectl device process launch` auto-starts the server.
    private static func launchModel() -> String? {
        let args = ProcessInfo.processInfo.arguments
        guard let i = args.firstIndex(of: "--model"), i + 1 < args.count else { return nil }
        return args[i + 1]
    }
}
