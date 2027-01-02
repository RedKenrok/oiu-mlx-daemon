import Foundation
import IOKit

/// What the settings need to know about the GPU before a model loads.
public enum GraphicsProcessor {
    /// Whether the GPU has tensor units that MLX uses (M5 and newer). It follows the rule of MLX's `metal::is_nax_available`, because the settings must agree with what the engine finds. It reads the IO registry (the list of devices that macOS keeps), because the `oiu` program must stay free of Metal and MLX.
    public static let hasTensorUnits: Bool = {
        guard #available(macOS 26.2, *) else { return false }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"))
        guard service != 0 else { return false }
        defer { IOObjectRelease(service) }
        let property = IORegistryEntryCreateCFProperty(
            service, "GPUConfigurationVariable" as CFString, kCFAllocatorDefault, 0)
        guard let values = property?.takeRetainedValue() as? [String: Any],
            let generation = values["gpu_gen"] as? Int
        else { return false }
        return hasTensorUnits(generation: generation, variant: values["gpu_var"] as? String)
    }()

    /// Whether a GPU generation has tensor units: from 17, or from 18 for the GPU of a phone (variant `P`).
    static func hasTensorUnits(generation: Int, variant: String?) -> Bool {
        generation >= (variant?.uppercased() == "P" ? 18 : 17)
    }
}

extension Configuration {
    /// Whether this build has the speed patches, which hold the kernels that some families need for an 8-bit cache.
    public static var hasSpeedPatches: Bool {
        #if OIU_REQUIRED_PATCHES_ONLY
            return false
        #else
            return true
        #endif
    }

    /// The bit width that `kv_bits = "auto"` gives: 8 when the family can read an 8-bit cache in this build, its measurements allow it as the default, and the GPU has tensor units. Otherwise it is 16.
    public static func automaticKVBits(
        for family: any ModelFamily, hasTensorUnits: @autoclosure () -> Bool = GraphicsProcessor.hasTensorUnits,
        hasSpeedPatches: Bool = Configuration.hasSpeedPatches
    ) -> Int {
        guard family.choosesEightBitCache, hasSpeedPatches || !family.eightBitCacheNeedsSpeedPatches else {
            return 16
        }
        return hasTensorUnits() ? 8 : 16
    }
}
