// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MonteCarlo_on_Metal",
    platforms: [
        .macOS(.v13)
    ],
    products: [
        .library(
            name: "MetalVaRCore",
            targets: ["MetalVaRCore"]
        ),
        .executable(
            name: "metal-var-mc",
            targets: ["MetalVaRCLI"]
        )
    ],
    targets: [
        .target(
            name: "MetalVaRCore",
            exclude: ["KernelSource"]
        ),
        .executableTarget(
            name: "MetalVaRCLI",
            dependencies: ["MetalVaRCore"]
        ),
        .testTarget(
            name: "MetalVaRCoreTests",
            dependencies: ["MetalVaRCore"]
        )
    ]
)
