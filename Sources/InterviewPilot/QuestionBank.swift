import Foundation

struct StudyQuestion: Codable, Identifiable {
    var id: String
    var kind: String
    var difficulty: String
    var prompt: String
    var followUp: String?
    var mediaFile: String?
    var sectionID: String? = nil
    var sectionTitle: String? = nil
    var sectionInstructions: String? = nil
}

struct QuestionBank: Codable {
    var version: String
    var isPlaceholder: Bool
    var questions: [StudyQuestion]
    var readingText: String
    var readingPrompt: String
    var openingText: String? = nil
    var assistedInstructions: String? = nil
    var unassistedInstructions: String? = nil

    /// Present a category's instructions on its first occurrence, including
    /// when the configured questions are interleaved across categories.
    func sectionIntroduction(at index: Int) -> String? {
        guard questions.indices.contains(index),
              let instructions = questions[index].sectionInstructions,
              !instructions.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        let section = questions[index].sectionID ?? questions[index].kind
        guard !questions[..<index].contains(where: { ($0.sectionID ?? $0.kind) == section }) else { return nil }
        return instructions
    }

    static func load(from root: URL) throws -> QuestionBank {
        let custom = root.appendingPathComponent("questions.json")
        let bundled = Bundle.module.url(forResource: "questions", withExtension: "json", subdirectory: "Resources")
        guard let source = FileManager.default.fileExists(atPath: custom.path) ? custom : bundled else {
            throw NSError(domain: "InterviewPilot", code: 1, userInfo: [NSLocalizedDescriptionKey: "Question configuration is missing."])
        }
        let value = try JSONDecoder().decode(Self.self, from: Data(contentsOf: source))
        guard !value.questions.isEmpty, Set(value.questions.map(\.id)).count == value.questions.count else {
            throw NSError(domain: "InterviewPilot", code: 2, userInfo: [NSLocalizedDescriptionKey: "The question bank needs unique question IDs and at least one question."])
        }
        return value
    }
}
