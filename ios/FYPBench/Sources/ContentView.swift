import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var server: ServerController
    @State private var models: [String] = []

    var body: some View {
        NavigationStack {
            List {
                Section("Server") {
                    LabeledContent("Status", value: server.status)
                    LabeledContent("Model", value: server.modelName ?? "—")
                    LabeledContent("Endpoint", value: "http://\(Self.wifiAddress() ?? "?"):\(ServerController.port)")
                    LabeledContent("Metrics", value: "port \(MetricsServer.port)")
                }
                Section("Models in Documents/models") {
                    if models.isEmpty {
                        Text("No .gguf files yet. Copy one with scripts/ios_deploy.sh or Finder.")
                            .foregroundStyle(.secondary)
                    }
                    ForEach(models, id: \.self) { model in
                        Button(model) { server.start(model: model) }
                            .disabled(server.modelName != nil)
                    }
                }
                Section {
                    Text("Keep this app in the foreground during a run. Relaunch the app to switch models.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .navigationTitle("FYP Bench")
            .onAppear { models = server.availableModels() }
            .refreshable { models = server.availableModels() }
        }
    }

    /// IPv4 address of the Wi-Fi interface, shown so the Mac knows where to connect.
    static func wifiAddress() -> String? {
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let first = ifaddr else { return nil }
        defer { freeifaddrs(ifaddr) }
        for ptr in sequence(first: first, next: { $0.pointee.ifa_next }) {
            let iface = ptr.pointee
            guard iface.ifa_addr.pointee.sa_family == UInt8(AF_INET),
                  String(cString: iface.ifa_name) == "en0" else { continue }
            var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            getnameinfo(iface.ifa_addr, socklen_t(iface.ifa_addr.pointee.sa_len),
                        &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST)
            return String(cString: host)
        }
        return nil
    }
}
