import CoreML
import Foundation

// Persistent stdio worker for Blindghost "blink" mode (Apple Neural Engine).
// Loads a fixed-shape [1, 256] CoreML `.mlpackage` (or compiled `.mlmodelc`)
// with `computeUnits = .all`, reads JSON lines `{ "input_ids": [...], "attention_mask": [...] }`,
// and writes `{ "pred_ids": [...] }` JSON lines back to stdout.

let maxLen = 256

struct RequestLine: Decodable {
    let input_ids: [Int]
    let attention_mask: [Int]
}

struct ResponseLine: Encodable {
    let pred_ids: [Int]
}

guard CommandLine.arguments.count >= 2 else {
    fputs("usage: ner_worker <path/to/model.mlpackage|model.mlmodelc>\n", stderr)
    exit(2)
}

let modelPath = URL(fileURLWithPath: CommandLine.arguments[1])
let compiledURL: URL
if modelPath.pathExtension == "mlmodelc" {
    compiledURL = modelPath
} else {
    do {
        compiledURL = try MLModel.compileModel(at: modelPath)
    } catch {
        fputs("failed to compile CoreML model: \(error)\n", stderr)
        exit(1)
    }
}

let config = MLModelConfiguration()
config.computeUnits = .all

let model: MLModel
do {
    model = try MLModel(contentsOf: compiledURL, configuration: config)
} catch {
    fputs("failed to load CoreML model: \(error)\n", stderr)
    exit(1)
}

func makeIntArray(_ values: [Int]) throws -> MLMultiArray {
    let arr = try MLMultiArray(shape: [1, NSNumber(value: maxLen)], dataType: .int32)
    let count = min(values.count, maxLen)
    for i in 0..<count {
        arr[i] = NSNumber(value: Int32(values[i]))
    }
    if count < maxLen {
        for i in count..<maxLen {
            arr[i] = 0
        }
    }
    return arr
}

func argmaxPerToken(_ logits: MLMultiArray, seqLen: Int) -> [Int] {
    let shape = logits.shape.map { $0.intValue }
    guard shape.count == 3 else { return [] }
    let tokens = min(seqLen, shape[1])
    let numLabels = shape[2]
    let ptr = logits.dataPointer
    var preds = [Int](repeating: 0, count: tokens)

    for t in 0..<tokens {
        var bestIdx = 0
        var bestVal: Float = -Float.infinity
        for l in 0..<numLabels {
            let offset = t * numLabels + l
            let val: Float
            switch logits.dataType {
            case .float16:
                #if arch(arm64)
                val = Float(ptr.assumingMemoryBound(to: Float16.self)[offset])
                #else
                val = logits[offset].floatValue
                #endif
            case .float32:
                val = ptr.assumingMemoryBound(to: Float32.self)[offset]
            case .double:
                val = Float(ptr.assumingMemoryBound(to: Double.self)[offset])
            default:
                val = logits[offset].floatValue
            }
            if val > bestVal {
                bestVal = val
                bestIdx = l
            }
        }
        preds[t] = bestIdx
    }
    return preds
}

let decoder = JSONDecoder()
let encoder = JSONEncoder()

while let line = readLine(strippingNewline: true) {
    if line.isEmpty { continue }
    guard let data = line.data(using: .utf8),
          let req = try? decoder.decode(RequestLine.self, from: data) else {
        fputs("{\"error\":\"invalid request json\"}\n", stderr)
        continue
    }

    do {
        let ids = try makeIntArray(req.input_ids)
        let mask = try makeIntArray(req.attention_mask)
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": MLFeatureValue(multiArray: ids),
            "attention_mask": MLFeatureValue(multiArray: mask),
        ])
        let output = try model.prediction(from: provider)
        guard let logits = output.featureValue(for: "logits")?.multiArrayValue else {
            fputs("{\"error\":\"missing logits output\"}\n", stderr)
            continue
        }
        let preds = argmaxPerToken(logits, seqLen: min(req.input_ids.count, maxLen))
        let respData = try encoder.encode(ResponseLine(pred_ids: preds))
        if let json = String(data: respData, encoding: .utf8) {
            print(json)
            fflush(stdout)
        }
    } catch {
        fputs("prediction error: \(error)\n", stderr)
    }
}
