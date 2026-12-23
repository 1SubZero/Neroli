// Licensed under GPLv3 or any later version; see LICENSE.txt.
import ARKit
import AVFoundation
import AzaharCore
import SwiftUI
import UIKit
import simd

/// Main-queue ARSession; only normalized face position is sent to the renderer.
/// No captured image or biometric data is stored, exported or transmitted.
final class HeadTracking: NSObject, ObservableObject, ARSessionDelegate {
    @Published private(set) var enabled = false
    @Published private(set) var status = "Off"
    @Published private(set) var position = SIMD2<Float>(repeating: 0)
    @Published var strength: Double = 0.75 { didSet { publishPose() } }
    @Published var gain: Double = 4.0 { didSet { publishPose() } }
    @Published var smoothing: Double = 0.65
    @Published var invertX = false { didSet { publishPose() } }
    @Published var invertY = false { didSet { publishPose() } }
    @Published var debugDepth = false { didSet { publishPose() } }

    private let ar = ARSession()
    private var running = false
    private var baseline: SIMD2<Float>?
    private var filtered = SIMD2<Float>(repeating: 0)
    private var lastOrientation: UIInterfaceOrientation?
    private var lastUI = 0.0
    private var epoch = 0
    private var suspended = false

    override init() {
        super.init()
        ar.delegate = self
        ar.delegateQueue = .main
    }

    func setEnabled(_ value: Bool) {
        if value { start() } else { stop() }
    }

    func calibrate() {
        baseline = nil
        filtered = .zero
        position = .zero
        publishPose()
    }

    private func start() {
        guard ARFaceTrackingConfiguration.isSupported else {
            status = "Face tracking unsupported on this device"
            enabled = false
            return
        }
        enabled = true
        epoch += 1
        let request = epoch
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: begin()
        case .notDetermined:
            status = "Requesting camera access"
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    guard let self = self, self.enabled, self.epoch == request else { return }
                    if granted {
                        if !self.suspended { self.begin() }
                    } else {
                        self.stop()
                        self.status = "Camera permission denied"
                    }
                }
            }
        default:
            stop()
            status = "Allow camera access in iPad Settings"
        }
    }

    private func begin() {
        guard enabled, !suspended, !running else { return }
        calibrate()
        let config = ARFaceTrackingConfiguration()
        config.isLightEstimationEnabled = false
        running = true
        lastOrientation = nil
        status = "Looking for a face"
        ar.run(config, options: [.resetTracking, .removeExistingAnchors])
        publishPose()
    }

    func suspend() {
        suspended = true
        running = false
        ar.pause()
        filtered = .zero
        AZEmulator.setHeadTracking(false, x: 0, y: 0, gain: Float(gain), debugDepth: false)
        if enabled { status = "Suspended" }
    }

    func resume() {
        suspended = false
        if enabled && AVCaptureDevice.authorizationStatus(for: .video) == .authorized { begin() }
    }

    func stop() {
        epoch += 1
        enabled = false
        suspend()
        suspended = false
        baseline = nil
        position = .zero
        status = "Off"
    }

    private func publishPose() {
        let active = enabled && running && !suspended
        let x = filtered.x * Float(strength) * (invertX ? -1 : 1)
        let y = filtered.y * Float(strength) * (invertY ? -1 : 1)
        AZEmulator.setHeadTracking(active, x: active ? x : 0, y: active ? y : 0,
                                   gain: Float(gain), debugDepth: active && debugDepth)
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard enabled, running else { return }
        guard let face = frame.anchors.compactMap({ $0 as? ARFaceAnchor }).first(where: { $0.isTracked }) else {
            filtered = .zero
            position = .zero
            status = "Looking for a face"
            publishPose()
            return
        }
        let orientation = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
            .first(where: { $0.activationState == .foregroundActive })?.interfaceOrientation ?? .portrait
        // Average the two eye centers, transform from face space to oriented camera space.
        let eye = (face.leftEyeTransform.columns.3 + face.rightEyeTransform.columns.3) * 0.5
        let point = frame.camera.viewMatrix(for: orientation) * face.transform * eye
        let distance = max(abs(point.z), 0.15)
        let pose = SIMD2<Float>(point.x / distance, -point.y / distance)
        guard pose.x.isFinite, pose.y.isFinite else { return }
        if lastOrientation != orientation || baseline == nil {
            baseline = pose
            filtered = .zero
            lastOrientation = orientation
        }
        let target = (pose - (baseline ?? pose)) * 0.23
        let alpha = Float(1.0 - smoothing)
        filtered += (target - filtered) * alpha
        publishPose()
        if frame.timestamp - lastUI > 0.15 {
            lastUI = frame.timestamp
            position = filtered
            switch AZEmulator.headTrackingStatus() {
            case 1: status = "Face tracked • Game depth ready"
            case 2: status = "Face tracked • Turn off conflicting graphics options"
            case 3: status = "Face tracked • Metal shader unavailable (see log)"
            default: status = "Face tracked • Waiting for game depth / resume game"
            }
        }
    }

    func sessionWasInterrupted(_ session: ARSession) {
        guard enabled else { return }
        filtered = .zero
        publishPose()
        status = "Camera interrupted"
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        guard enabled, !suspended else { return }
        running = false
        begin()
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        guard enabled else { return }
        stop()
        status = "Camera error: \(error.localizedDescription)"
        AZEmulator.log("TrueDepth: \(error.localizedDescription)")
    }
}

struct HeadTrackingSettings: View {
    @ObservedObject var tracking: HeadTracking
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section("Experimental") {
                    Toggle("Enable head-tracked 3D", isOn: Binding(get: { tracking.enabled }, set: { tracking.setEnabled($0) }))
                    Text(tracking.status).font(.footnote).foregroundStyle(.secondary)
                    Text(String(format: "X: %.3f   Y: %.3f", tracking.position.x, tracking.position.y))
                        .font(.caption.monospacedDigit())
                    Button("Calibrate center") { tracking.calibrate() }
                }
                Section("Depth and motion") {
                    Text("Stable reprojection: limited parallax, depth-edge checks, no edge bending. Hidden surfaces and HUD can still show artifacts.")
                        .font(.footnote).foregroundStyle(.secondary)
                    Text("Strength: \(tracking.strength, specifier: "%.2f")")
                    Slider(value: $tracking.strength, in: 0...2, step: 0.05)
                    Text("Depth gain: \(tracking.gain, specifier: "%.2f")")
                    Slider(value: $tracking.gain, in: 0.25...12, step: 0.25)
                    Text("Smoothing: \(tracking.smoothing, specifier: "%.2f")")
                    Slider(value: $tracking.smoothing, in: 0...0.9, step: 0.05)
                    Toggle("Invert horizontal motion", isOn: $tracking.invertX)
                    Toggle("Invert vertical motion", isOn: $tracking.invertY)
                    Toggle("Show depth map (diagnostic)", isOn: $tracking.debugDepth)
                }
                Section("Compatibility") {
                    Text("Use stereo Off, MetalFX upscaling Off, frame generation Off, temporal AA/jitter Off, motion view Off and no custom post shader. Resume the game to see the effect. Some games do not expose usable depth; the normal picture is shown instead. HUD in the top picture may warp. Games using the front camera may conflict.")
                    Button("Restore defaults") {
                        tracking.strength = 0.75; tracking.gain = 4; tracking.smoothing = 0.65
                        tracking.invertX = false; tracking.invertY = false; tracking.debugDepth = false
                        tracking.calibrate()
                    }
                }
            }
            .navigationTitle("TrueDepth 3D Lab · V0.2")
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
    }
}
