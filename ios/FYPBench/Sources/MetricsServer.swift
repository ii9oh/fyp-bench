import Foundation
import Network
import UIKit

/// Tiny HTTP endpoint (port 8081, GET /metrics) exposing what the Mac-side runner can't
/// see from outside: the app's memory footprint, thermal state and battery level.
final class MetricsServer {
    static let port: UInt16 = 8081

    private var listener: NWListener?
    private var peakFootprint: UInt64 = 0
    private let queue = DispatchQueue(label: "metrics")
    private var sampler: DispatchSourceTimer?

    func start() {
        UIDevice.current.isBatteryMonitoringEnabled = true
        startSampler()
        do {
            let listener = try NWListener(using: .tcp, on: NWEndpoint.Port(rawValue: Self.port)!)
            listener.newConnectionHandler = { [weak self] conn in self?.handle(conn) }
            listener.start(queue: queue)
            self.listener = listener
        } catch {
            print("metrics server failed: \(error)")
        }
    }

    /// Peak footprint is tracked here because a single /metrics poll can miss short spikes.
    private func startSampler() {
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now(), repeating: .milliseconds(200))
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            self.peakFootprint = max(self.peakFootprint, Self.physFootprint())
        }
        timer.resume()
        sampler = timer
    }

    private func handle(_ conn: NWConnection) {
        conn.start(queue: queue)
        conn.receive(minimumIncompleteLength: 1, maximumLength: 4096) { [weak self] data, _, _, _ in
            guard let self else { return }
            let request = data.flatMap { String(data: $0, encoding: .utf8) } ?? ""
            if request.hasPrefix("POST /reset-peak") { self.peakFootprint = Self.physFootprint() }
            let body = (try? JSONSerialization.data(withJSONObject: self.snapshot())) ?? Data()
            var response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            response += "Content-Length: \(body.count)\r\nConnection: close\r\n\r\n"
            var payload = Data(response.utf8)
            payload.append(body)
            conn.send(content: payload, completion: .contentProcessed { _ in conn.cancel() })
        }
    }

    private func snapshot() -> [String: Any] {
        let now = Self.physFootprint()
        peakFootprint = max(peakFootprint, now)
        var info = [String: Any]()
        DispatchQueue.main.sync {
            let device = UIDevice.current
            info = [
                "battery_level": device.batteryLevel,
                "battery_state": device.batteryState.rawValue,
                "ios_version": device.systemVersion,
            ]
        }
        info["t"] = Date().timeIntervalSince1970
        info["footprint_mb"] = Double(now) / 1_048_576
        info["peak_footprint_mb"] = Double(peakFootprint) / 1_048_576
        info["thermal_state"] = ProcessInfo.processInfo.thermalState.rawValue
        info["low_power_mode"] = ProcessInfo.processInfo.isLowPowerModeEnabled
        info["device_model"] = Self.hardwareModel()
        return info
    }

    static func physFootprint() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? info.phys_footprint : 0
    }

    static func hardwareModel() -> String {
        var size = 0
        sysctlbyname("hw.machine", nil, &size, nil, 0)
        var machine = [CChar](repeating: 0, count: size)
        sysctlbyname("hw.machine", &machine, &size, nil, 0)
        return String(cString: machine)
    }
}
