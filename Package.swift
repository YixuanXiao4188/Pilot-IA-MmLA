// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "InterviewPilot",
    platforms: [.macOS(.v13)],
    products: [
        .library(name: "StudyCore", targets: ["StudyCore"]),
        .executable(name: "InterviewPilot", targets: ["InterviewPilot"])
    ],
    targets: [
        .target(name: "StudyCore"),
        .executableTarget(name: "InterviewPilot", dependencies: ["StudyCore"],
                          resources: [.copy("Resources")]),
        .testTarget(name: "StudyCoreTests", dependencies: ["StudyCore"])
    ]
)
