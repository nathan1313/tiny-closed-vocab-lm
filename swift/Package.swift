// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "TinyClosedVocabLM",
    platforms: [
        .macOS(.v13),
        .iOS(.v16),
    ],
    products: [
        .library(
            name: "TinyClosedVocabLM",
            targets: ["TinyClosedVocabLM"]
        ),
    ],
    targets: [
        .target(
            name: "TinyClosedVocabLM",
            linkerSettings: [
                .linkedFramework("Accelerate"),
            ]
        ),
        .testTarget(
            name: "TinyClosedVocabLMTests",
            dependencies: ["TinyClosedVocabLM"]
        ),
    ]
)
