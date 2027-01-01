import Foundation
import MLX
import MLXLMCommon
import Testing
import os

@testable import OIUConfig
@testable import OIUEngine
@testable import OIUPrompt
@testable import OIUProtocol

/// The decisions the daemon makes under memory pressure, without a model.
struct MemoryPressureTests {
    /// An entry with a filled attention layer, so the cache can measure its size.
    static func entry(tokens: [Int], lastUse: Int) -> PromptCache.Entry {
        let attention = KVCacheSimple()
        let values = MLXArray.zeros([1, 2, tokens.count, 8])
        _ = attention.update(keys: values, values: values)
        let entry = PromptCache.Entry(layers: [attention])
        entry.tokens = tokens
        entry.lastUse = lastUse
        return entry
    }

    /// A daemon without a model must not start MLX, and the first change must still know MLX's own limits.
    @Test func readsMLXLimitsOnlyWhenTheyAreNeeded() async {
        let memoryLimit = OSAllocatedUnfairLock(initialState: 100)
        let reads = OSAllocatedUnfairLock(initialState: 0)
        let settings = MLXProcessSettings(
            readMemoryLimit: {
                reads.withLock { $0 += 1 }
                return memoryLimit.withLock { $0 }
            },
            readBufferCacheLimit: { 50 },
            writeMemoryLimit: { limit in memoryLimit.withLock { $0 = limit } },
            writeBufferCacheLimit: { _ in }, clearCache: {}, releaseWired: {})
        #expect(reads.withLock { $0 } == 0)

        await settings.applyBackedTablesLimit(backedTableBytes: 20)
        #expect(memoryLimit.withLock { $0 } == 120)
        await settings.applyBackedTablesLimit(backedTableBytes: 30)
        #expect(memoryLimit.withLock { $0 } == 130)
        #expect(settings.defaultBufferCacheLimit == 50)
        await settings.releaseAllForUnload()
        #expect(memoryLimit.withLock { $0 } == 100)
        #expect(reads.withLock { $0 } == 1)
    }

    /// A plan for 128 experts of 128 MiB per layer, so 16 GiB together. Prompts take 1 GiB, and a prompt step 1 to 4 GiB.
    private static func expertPlan(memory: ExpertMemory = .automatic, current: Int, isFixed: Bool = false) -> ExpertPlan
    {
        var plan = ExpertPlan(
            memory: memory, expertsPerLayer: 128, fewest: 8, bytesPerSlot: 1 << 27, isFixed: isFixed,
            promptBytes: 1 << 30, stepTokens: 2048, longestStepTokens: 8192, bytesPerStepToken: 1 << 19)
        plan.current = current
        return plan
    }

    /// The setting limits the largest size, and oiu never shrinks below a quarter of the experts by itself.
    @Test func expertPlanStaysWithinItsLimits() {
        let automatic = Self.expertPlan(current: 128)
        #expect((automatic.smallest, automatic.largest) == (32, 128))
        let half = Self.expertPlan(memory: .atMost(.megabytes(8600)), current: 64)
        #expect((half.smallest, half.largest) == (32, 64))
        // A setting below a quarter is also the smallest size, and a token must find all of its experts.
        let few = Self.expertPlan(memory: .atMost(.megabytes(2200)), current: 16)
        #expect((few.smallest, few.largest) == (16, 16))
        #expect(Self.expertPlan(memory: .atMost(.megabytes(100)), current: 8).largest == 8)
        // A calibration measures with the smallest size.
        #expect(Self.expertPlan(current: 32, isFixed: true).largest == 32)

        // Prompts and a step need 2 GiB.
        #expect(automatic.fitting(room: 18 << 30) == 128)
        #expect(automatic.fitting(room: 14 << 30) == 96)
        #expect(automatic.fitting(room: 1 << 30) == 32)
        // Cached prompts take the room that is meant for prompts, and not more.
        #expect(automatic.fitting(room: 35 << 29, cachedBytes: 1 << 29) == 128)
        // Half of that room stays free for the next request.
        #expect(automatic.fitting(room: 35 << 29, cachedBytes: 9 << 30) == 128)
        #expect(automatic.fitting(room: 13 << 30, cachedBytes: 9 << 30) == 92)
        #expect(half.fitting(room: 30 << 30) == 64)

        #expect(automatic.shrunk(by: 0) == 128)
        // A change frees at least an eighth.
        #expect(automatic.shrunk(by: 1) == 112)
        #expect(automatic.shrunk(by: 4 << 30) == 96)
        #expect(automatic.shrunk(by: 100 << 30) == 32)
        #expect(Self.expertPlan(current: 32).releasableBytes == 0)
    }

    /// Long steps are worth fewer experts when they save at least three steps, and enough of them for the answers that follow.
    @Test func longStepsMustGainMoreThanAnswersLose() {
        let plan = Self.expertPlan(current: 96)
        let threeSteps = 3 * ExpertPlan.answerTokensPerStep
        // One step instead of three, and then one instead of four.
        #expect(!plan.gains(fromStepsOf: 8192, promptTokens: 6144, answerTokens: 0))
        #expect(plan.gains(fromStepsOf: 8192, promptTokens: 6145, answerTokens: 0))
        #expect(plan.gains(fromStepsOf: 8192, promptTokens: 8192, answerTokens: threeSteps))
        #expect(!plan.gains(fromStepsOf: 8192, promptTokens: 8192, answerTokens: threeSteps + 1))
        // Two steps instead of four.
        #expect(!plan.gains(fromStepsOf: 4096, promptTokens: 8192, answerTokens: 0))
        // A small Mac reads in short steps, which use fewer experts each.
        let shortSteps = ExpertPlan(
            memory: .automatic, expertsPerLayer: 128, fewest: 8, bytesPerSlot: 1 << 27, promptBytes: 1 << 30,
            stepTokens: 512, longestStepTokens: 8192, bytesPerStepToken: 1 << 19)
        #expect(!shortSteps.gains(fromStepsOf: 8192, promptTokens: 6144, answerTokens: 0))
        #expect(shortSteps.gains(fromStepsOf: 8192, promptTokens: 6145, answerTokens: 0))
    }

    /// Experts leave for the longest steps that they can make room for, and stay when that gains nothing.
    @Test func expertsLeaveOnlyForStepsThatFit() {
        /// What a prompt of 32,768 tokens misses, with 4 GiB of cache and a step of 512 KiB per token, when `free` GiB of the working set are free.
        func missing(current: Int, free: Int, memoryGuard: MemoryGuard = .balanced, available: Int = 20) -> (Int, Int?)
        {
            let governor = EngineMemoryGovernor(
                backedTableBytes: 0, cacheBudgetBytes: 1 << 30, residentTokenLimit: nil, memoryGuard: memoryGuard,
                experts: Self.expertPlan(current: current), workingSetBytes: 20 << 30)
            governor.makeRoomForRequest(
                prompt: RenderedPrompt(tokens: Array(0..<32_768), primedReasoning: false), key: nil, answerTokens: 0,
                cache: PromptCache(budget: 1 << 30), hasDrafter: false, snapshotInterval: 0, activeMemory: 0)
            let missing = governor.missingBytesForRequest(
                cacheBytesPerToken: 1 << 17, activeMemory: (19 - free) << 30, availableBytes: available << 30)
            return (missing.bytes, missing.longStep)
        }
        #expect(missing(current: 96, free: 5) == (3 << 30, 8192))
        // The experts can free 1 GiB, which is enough for steps of 4,096 tokens, and then only for the request.
        #expect(missing(current: 40, free: 5) == (1 << 30, 4096))
        #expect(missing(current: 40, free: 4) == (1 << 30, nil))
        #expect(missing(current: 96, free: 8) == (0, nil))
        // Without the memory guard, the system still decides about longer steps, because `promptStep` counts it too.
        #expect(missing(current: 96, free: 8, memoryGuard: .off, available: 6) == (5 << 29, 8192))
    }

    /// After experts left memory, the step waits for the counters of macOS, but not for ever.
    @Test func promptStepWaitsForFreedMemory() async {
        /// The step that is chosen, and how often it was read, when the memory counts as free from the third reading on.
        func step(within delay: Duration) async -> (step: Int, reads: Int) {
            var reads = 0
            let step = await EngineActor.promptStep(reaching: 8192, within: delay) {
                reads += 1
                return reads < 3 ? 2048 : 8192
            }
            return (step, reads)
        }
        #expect(await step(within: .seconds(60)) == (8192, 3))
        #expect(await step(within: .zero) == (2048, 1))
    }

    /// Experts leave memory only for what a request is short of, and come back only when there is clearly room.
    @Test func expertsFollowTheRoomForRequests() {
        func governor(current: Int, prompt: Int = 8192) -> EngineMemoryGovernor {
            let governor = EngineMemoryGovernor(
                backedTableBytes: 4 << 30, cacheBudgetBytes: 1 << 30, residentTokenLimit: nil,
                memoryGuard: .balanced, experts: Self.expertPlan(current: current), workingSetBytes: 20 << 30)
            governor.makeRoomForRequest(
                prompt: RenderedPrompt(tokens: Array(0..<prompt), primedReasoning: false), key: nil, answerTokens: 0,
                cache: PromptCache(budget: 1 << 30), hasDrafter: false, snapshotInterval: 0, activeMemory: 0)
            return governor
        }
        /// The missing bytes for a prompt of 1 GiB of cache and a step of 1 GiB, with 19 GiB of the working set to fill.
        func missing(model: Int, available: Int, prompt: Int = 8192, current: Int = 128, answer: Int = 4096) -> Int {
            let governor = governor(current: current, prompt: prompt)
            governor.recordAnswer(tokens: answer)
            return governor.missingBytesForRequest(
                cacheBytesPerToken: 1 << 17, activeMemory: (4 + model) << 30, availableBytes: available << 30
            ).bytes
        }
        #expect(missing(model: 17, available: 10) == 0)
        #expect(missing(model: 18, available: 10) == 1 << 30)
        // The system has 1 GiB, of which 512 MiB stay free.
        #expect(missing(model: 10, available: 1) == 3 << 29)
        // A prompt of 8 GiB also gets the 3 GiB more of a long step, but only when experts are on the SSD anyway.
        #expect(missing(model: 10, available: 10, prompt: 65_536) == 0)
        #expect(missing(model: 11, available: 10, prompt: 65_536) == 4 << 30)
        #expect(missing(model: 10, available: 10, prompt: 65_536, current: 96) == 3 << 30)
        // After short answers, a prompt of 1 GiB gets them too. After long ones it does not.
        #expect(missing(model: 15, available: 10, current: 96, answer: 200) == 1 << 30)
        #expect(missing(model: 15, available: 10, current: 96) == 0)

        // An answer counts the same working set, but not the free memory of the system. Nothing has measured a token yet, so only what is over the limit counts.
        let answering = governor(current: 128)
        #expect(answering.missingBytesForAnswer(growingTokens: 8192, hasDrafter: false, activeMemory: 22 << 30) == 0)
        #expect(
            answering.missingBytesForAnswer(growingTokens: 8192, hasDrafter: false, activeMemory: 24 << 30) == 1 << 30)

        // The model takes 2 GiB without its experts.
        #expect(governor(current: 32).expertsToGrowTo(activeMemory: 10 << 30, availableBytes: 30 << 30) == 120)
        // With 3.5 GiB free, 12 more experts fit. With 2.5 GiB, 4 more would fit, which is less than a sixteenth.
        #expect(governor(current: 32).expertsToGrowTo(activeMemory: 10 << 30, availableBytes: 4 << 30) == 44)
        #expect(governor(current: 32).expertsToGrowTo(activeMemory: 10 << 30, availableBytes: 3 << 30) == nil)
        #expect(governor(current: 128).expertsToGrowTo(activeMemory: 22 << 30, availableBytes: 30 << 30) == nil)

        // The memory of the experts follows the plan, and a prompt that needs it is not refused early.
        let shrunk = governor(current: 128)
        let cache = PromptCache(budget: 1 << 30)
        shrunk.recordWarmUpPeak(peakMemory: 22 << 30, activeMemory: 22 << 30)
        var facts = shrunk.facts(from: cache)
        #expect(facts.releasableExpertBytes == 12 << 30)
        #expect(facts.expertsCanGrow == false)
        facts.bytesPerToken = 1 << 20
        let prompt = RenderedPrompt(tokens: Array(0..<8192), primedReasoning: false)
        #expect(
            EngineMemoryGovernor.canEverFit(
                prompt: prompt, facts: facts, memoryGuard: .balanced, availableBytes: 1 << 30) == nil)
        shrunk.recordExperts(32)
        facts = shrunk.facts(from: cache)
        #expect(
            facts.expertMemory
                == ExpertMemoryStatus(
                    expertsInMemory: 32, expertsPerLayer: 128, expertBytes: 4 << 30, otherModelBytes: 2 << 30))
        #expect(facts.releasableExpertBytes == 0)
        #expect(facts.expertsCanGrow)
        facts.bytesPerToken = 1 << 20
        #expect(
            EngineMemoryGovernor.canEverFit(
                prompt: prompt, facts: facts, memoryGuard: .balanced, availableBytes: 1 << 30) != nil)
    }

    /// With streamed experts, a prompt step grows only as far as the GPU working set and the free memory allow, and the pool of freed buffers stays small.
    @Test func streamedPromptStepsFollowTheFreeMemory() {
        func governor(streamsExperts: Bool, memoryGuard: MemoryGuard = .balanced) -> EngineMemoryGovernor {
            EngineMemoryGovernor(
                backedTableBytes: 4 << 30, cacheBudgetBytes: 1 << 30, residentTokenLimit: nil,
                memoryGuard: memoryGuard, experts: Self.expertPlan(current: streamsExperts ? 32 : 128),
                workingSetBytes: 20 << 30)
        }
        // 1 MiB per token of a step, and 128 KiB of cache per token before a request has measured it.
        let memory = PromptStepMemory(bytesPerStepToken: 1 << 20, cacheBytesPerToken: 1 << 17)
        /// The step for a new prompt of 8,192 tokens without answer (1 GiB of cache), on a model of 8 GiB with 4 GiB of tables in the checkpoint file.
        func step(
            active: Int = 12 << 30, available: Int, largest: Int = 8192, prompt: Int = 8192,
            memoryGuard: MemoryGuard = .balanced
        ) -> Int {
            let governor = governor(streamsExperts: true, memoryGuard: memoryGuard)
            governor.makeRoomForRequest(
                prompt: RenderedPrompt(tokens: Array(0..<prompt), primedReasoning: false), key: nil, answerTokens: 0,
                cache: PromptCache(budget: 1 << 30), hasDrafter: false, snapshotInterval: 0, activeMemory: active)
            return governor.promptStep(
                base: 2048, largest: largest, memory: memory, activeMemory: active, availableBytes: available)
        }
        // 8 GiB for the step, 1 GiB for the cache and the margin of 512 MiB.
        #expect(step(available: 10 << 30) == 8192)
        #expect(step(available: 9 << 30) == 4096)
        #expect(step(available: 10 << 30, prompt: 16384) == 4096)
        // Too little memory never makes the step shorter than the setting.
        #expect(step(available: 1 << 30) == 2048)
        // Of the working set, 19 GiB may fill. 13 GiB and the cache are taken.
        #expect(step(active: 17 << 30, available: 16 << 30) == 4096)
        // A step that the user set is also the largest.
        #expect(step(available: 16 << 30, largest: 2048) == 2048)
        #expect(step(available: 9 << 30, memoryGuard: .off) == 4096)

        let pool = { (governor: EngineMemoryGovernor) in
            governor.computeBufferCacheLimit(activeMemory: 12 << 30, defaultLimit: 30 << 30)
        }
        #expect(pool(governor(streamsExperts: true)) == 1 << 30)
        #expect((pool(governor(streamsExperts: false)) ?? 0) > 6 << 30)
    }

    /// A warning keeps only the most recent entry in memory, and the system counters can be read.
    @Test func shedsAllButTheLatestEntry() {
        let cache = PromptCache(budget: Int.max)
        for (index, tokens) in [[1, 2, 3], [4, 5, 6, 7], [8, 9]].enumerated() {
            cache.store(Self.entry(tokens: tokens, lastUse: index))
        }
        #expect(cache.entries.count == 3)
        #expect(cache.shed() == 2)
        #expect(cache.entries.map(\.tokens) == [[8, 9]])
        #expect(cache.latestTokens == [8, 9])
        #expect((cache.bytesPerToken ?? 0) > 0)
        #expect(MemoryBudget.availableBytes() != nil)
        #expect(MemoryBudget.availableBytes(memoryGuard: .off) == nil)
        // A request that needs the memory of the most recent entry too gets it.
        #expect(cache.evictAll() == 1)
        #expect(cache.entries.isEmpty)
    }

    /// Under critical memory pressure, the writes of cold entries end at the next entry, and the
    /// latest entry still gets written before the exit.
    @Test func coldWritesEndWhenTheDaemonStops() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30)
        // A budget of nothing keeps only the newest entry in memory and queues the others.
        let cache = PromptCache(budget: 0, disk: disk)
        for (index, tokens) in [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]].enumerated() {
            let entry = DiskCacheTests.entry(tokens: tokens, snapshots: [2])
            entry.lastUse = index
            cache.store(entry)
        }
        #expect(disk.records.isEmpty)
        // The daemon is asked to stop while the first cold entry is written.
        var checks = 0
        let stopAfterOneEntry = {
            checks += 1
            return checks > 1
        }
        #expect(cache.writePending(stoppingWhen: stopAfterOneEntry) == 1)
        #expect(disk.records.count == 1)
        #expect(cache.writePending() == 0)
        cache.writeLatest()
        #expect(disk.records.count == 2)
    }

    /// A conversation that left the budget is still in memory until its SSD write, so its next request continues it, and it is then no longer written.
    @Test func continuesAnEntryThatWaitsForItsWrite() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30)
        let cache = PromptCache(budget: 0, disk: disk)
        for (index, tokens) in [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]].enumerated() {
            let entry = DiskCacheTests.entry(tokens: tokens, snapshots: [2])
            entry.resumeLength = 2
            entry.lastUse = index
            cache.store(entry)
        }
        let lease = try cache.lease(tokens: [5, 6, 20, 21], key: nil) { [KVCacheSimple(), MambaCache()] }
        #expect(lease.decision == .hit)
        #expect(lease.reused == 2)
        #expect(cache.writePending() == 1)
        #expect(disk.records.values.map(\.tokens) == [[1, 2]])
    }

    /// The entry that a request continues stays, also when it waits for its SSD write.
    @Test func makingRoomKeepsAContinuedEntryThatWaits() throws {
        let directory = try DiskCacheTests.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let disk = try DiskCache(cacheDirectory: directory.path, fingerprint: "test", limit: 1 << 30)
        let cache = PromptCache(budget: 0, disk: disk)
        cache.store(Self.entry(tokens: Array(0..<40), lastUse: 0))
        cache.store(Self.entry(tokens: Array(100..<130), lastUse: 1))
        #expect(cache.hasPendingWrites)
        #expect(cache.makeRoom(for: Array(0..<50), bytes: Int.max) == 1)
        #expect(cache.entries.isEmpty)
        #expect(cache.hasPendingWrites)
    }

    /// A branch allocates rows for the shared start and its new tokens, not for the whole conversation it comes from.
    @Test func branchHoldsOnlyTheSharedStart() {
        /// `count` rows of keys or values.
        func rows(_ count: Int) -> MLXArray { MLXArray.ones([1, 2, count, 8]) }
        let plain = KVCacheSimple()
        let first = KVCacheSimple()
        let second = KVCacheSimple()
        for layer in [plain, first, second] { _ = layer.update(keys: rows(10_000), values: rows(10_000)) }
        let entry = PromptCache.Entry(layers: [plain, CacheList(first, second)])
        entry.tokens = Array(0..<10_000)
        let head = KVCacheSimple()
        _ = head.update(keys: rows(9_999), values: rows(9_999))
        let drafter = PromptCache.Drafter(layers: [head])
        drafter.boundaries = [100: MLXArray([1])]
        entry.drafter = drafter

        let branch = entry.branch(at: 100)
        let layers =
            branch.layers.flatMap { PromptCache.Entry.parts(of: $0) } + (branch.drafter?.layers ?? [])
        #expect(layers.count == 4)
        for layer in layers {
            _ = layer.update(keys: rows(10), values: rows(10))
            // The cache grows in steps of 256 rows.
            #expect(layer.innerState().allSatisfy { $0.dim(2) <= 100 + 256 })
            #expect(layer.state[0].sum().item(Float.self) == Float(layer.offset * 16))
        }
        #expect(plain.offset == 10_000)
        #expect(first.offset == 10_000)
    }

    /// Before a request, the oldest entries leave memory until the held tokens and the new
    /// ones fit the calibrated limit, but the entry the request continues stays.
    @Test func makesRoomForANewPrompt() {
        let cache = PromptCache(budget: Int.max)
        let continued = Self.entry(tokens: Array(0..<40), lastUse: 0)
        cache.store(continued)
        cache.store(Self.entry(tokens: Array(100..<130), lastUse: 1))
        cache.store(Self.entry(tokens: Array(200..<220), lastUse: 2))
        // 90 tokens held, so 10 new ones and a 5-token answer fit within 105.
        #expect(cache.makeRoom(for: Array(0..<50), answerTokens: 5, limit: 105) == 0)
        // 25 new tokens and the answer need the 30-token entry, the oldest besides the continued one, to leave.
        #expect(cache.makeRoom(for: Array(0..<65), answerTokens: 5, limit: 105) == 1)
        #expect(cache.entries.map(\.tokens.count).sorted() == [20, 40])
        // A new conversation continues nothing, so every other entry may leave, the newest last.
        #expect(cache.makeRoom(for: Array(500..<580), answerTokens: 5, limit: 105) == 1)
        #expect(cache.entries.map(\.tokens.count) == [20])
    }

    /// The token limit counts the answer that the layers of an entry hold after its prompt.
    @Test func countsFinishedAnswersInTheTokenLimit() {
        let cache = PromptCache(budget: Int.max)
        let answered = Self.entry(tokens: Array(100..<150), lastUse: 0)
        answered.tokens = Array(100..<130)
        cache.store(answered)
        cache.store(Self.entry(tokens: Array(200..<220), lastUse: 1))
        #expect(answered.heldPositions == 50)
        // The entries hold 70 positions, although their prompts have 50 tokens.
        #expect(cache.makeRoom(for: Array(500..<530), answerTokens: 0, limit: 100) == 0)
        #expect(cache.makeRoom(for: Array(500..<530), answerTokens: 0, limit: 99) == 1)
        #expect(cache.entries.map(\.tokens.count) == [20])
    }

    /// Memory that a move does not free, because a branch shares it, leads to another move.
    @Test func measuresMemoryAgainAfterEachMove() {
        let cache = PromptCache(budget: Int.max)
        for index in 0..<3 {
            cache.store(Self.entry(tokens: Array(index * 100..<index * 100 + 30), lastUse: index))
        }
        let workingSet = 1 << 20
        let governor = EngineMemoryGovernor(
            backedTableBytes: 0, cacheBudgetBytes: 0, residentTokenLimit: nil, memoryGuard: .balanced,
            workingSetBytes: workingSet)
        let ceiling = Int(Double(workingSet) * EngineMemoryGovernor.workingSetShareForRequests)
        // The first move frees nothing, and the second one frees enough.
        var measurements = [ceiling + 1, ceiling + 1, 0]
        let moved = governor.makeRoomForAnswer(
            heldTokens: 0, growingTokens: 0, cache: cache, hasDrafter: false,
            activeMemory: { measurements.removeFirst() })
        #expect(moved == 2)
        #expect(measurements.isEmpty)
        #expect(cache.entries.map(\.lastUse) == [2])
    }

    /// The token loop asks for more room while it handles the tokens of an answer.
    @Test func tokenLoopAsksForRoom() {
        let step = AnswerReservation.stepTokens
        let margin = AnswerReservation.marginTokens
        let requests = OSAllocatedUnfairLock(initialState: [[Int]]())
        var handler = LoopAndStopTokenLoopHandler(
            base: RawTextTokenLoopHandler(tokenizer: CutOffToolCallHandlerTests.ScalarTokenizer()),
            stopSequences: [], textHoldsToolCalls: false,
            outcome: OSAllocatedUnfairLock(initialState: LoopAndStopOutcome()),
            reservation: AnswerReservation(reservedTokens: step, maxTokens: step + 100),
            makeRoom: { generated, growing in requests.withLock { $0.append([generated, growing]) } })
        for index in 0..<step {
            // Different characters keep the loop detector from ending the answer.
            _ = handler.onToken(0x4E00 + index, logProbabilities: nil) { _ in true }
        }
        #expect(requests.withLock { $0 } == [[step - margin, margin + 100]])
    }

    /// An answer gets the room of the longest recent answer, and never more than it may write.
    @Test func reservesTheLongestRecentAnswer() {
        let governor = EngineMemoryGovernor(
            backedTableBytes: 0, cacheBudgetBytes: 0, residentTokenLimit: nil, memoryGuard: .balanced,
            workingSetBytes: nil)
        #expect(governor.reservedAnswerTokens(maxTokens: 100_000) == AnswerReservation.stepTokens)
        #expect(governor.reservedAnswerTokens(maxTokens: 100) == 100)
        governor.recordAnswer(tokens: 9000)
        governor.recordAnswer(tokens: 20)
        #expect(governor.reservedAnswerTokens(maxTokens: 100_000) == 9000)
        // The long answer counts until enough newer ones have followed.
        for _ in 1..<EngineMemoryGovernor.recentAnswerCount { governor.recordAnswer(tokens: 20) }
        #expect(governor.reservedAnswerTokens(maxTokens: 100_000) == AnswerReservation.stepTokens)
    }

    /// A long answer gets more room before its reservation runs out, up to its longest length.
    @Test func growsTheReservationInSteps() {
        let step = AnswerReservation.stepTokens
        var reservation = AnswerReservation(reservedTokens: step, maxTokens: 2 * step + 100)
        var growth: [Int: Int] = [:]
        for token in 1...reservation.maxTokens {
            if let tokens = reservation.addToken() { growth[token] = tokens }
            #expect(reservation.reservedTokens >= token)
        }
        let margin = AnswerReservation.marginTokens
        #expect(growth == [step - margin: step + margin, 2 * step - margin: margin + 100])
        // An answer that has all of its room from the start asks for nothing.
        var short = AnswerReservation(reservedTokens: 10, maxTokens: 10)
        #expect((1...10).allSatisfy { _ in short.addToken() == nil })
    }

    /// While an answer grows, the oldest entries leave memory for the token limit and for the working set.
    @Test func makesRoomWhileAnAnswerGrows() {
        /// Returns the token counts of the entries that stay when an answer with 50 tokens in memory may add 20.
        func kept(residentTokenLimit: Int?, workingSetBytes: Int?, activeMemory: Int) -> [Int] {
            let cache = PromptCache(budget: Int.max)
            cache.store(Self.entry(tokens: Array(100..<130), lastUse: 1))
            cache.store(Self.entry(tokens: Array(200..<220), lastUse: 2))
            let governor = EngineMemoryGovernor(
                backedTableBytes: 0, cacheBudgetBytes: 0, residentTokenLimit: residentTokenLimit,
                memoryGuard: .balanced, workingSetBytes: workingSetBytes)
            governor.recordMeasurements(from: cache)
            governor.makeRoomForAnswer(
                heldTokens: 50, growingTokens: 20, cache: cache, hasDrafter: false, activeMemory: { activeMemory })
            return cache.entries.map(\.tokens.count).sorted()
        }
        #expect(kept(residentTokenLimit: 120, workingSetBytes: nil, activeMemory: 0) == [20, 30])
        #expect(kept(residentTokenLimit: 119, workingSetBytes: nil, activeMemory: 0) == [20])
        #expect(kept(residentTokenLimit: nil, workingSetBytes: 1 << 20, activeMemory: 0) == [20, 30])
        #expect(kept(residentTokenLimit: nil, workingSetBytes: 1 << 20, activeMemory: 1 << 20) == [])
    }

    /// Before a request, the oldest entries leave memory until they held the bytes that the
    /// step needs, counting every byte of an entry, but the entry the request continues stays.
    @Test func makesRoomInBytesForAStep() {
        let cache = PromptCache(budget: Int.max)
        let continued = Self.entry(tokens: Array(0..<40), lastUse: 0)
        let older = Self.entry(tokens: Array(100..<130), lastUse: 1)
        let newer = Self.entry(tokens: Array(200..<220), lastUse: 2)
        for entry in [continued, older, newer] { cache.store(entry) }
        #expect(cache.makeRoom(for: Array(0..<50), bytes: 0) == 0)
        // The oldest entry besides the continued one is enough.
        #expect(cache.makeRoom(for: Array(0..<50), bytes: older.bytes) == 1)
        #expect(cache.entries.map(\.tokens.count).sorted() == [20, 40])
        #expect(cache.makeRoom(for: Array(0..<50), bytes: Int.max) == 1)
        #expect(cache.entries.map(\.tokens.count) == [40])
    }

    /// The next turn of an older conversation keeps that conversation, and the newer one leaves.
    @Test func sheddingKeepsTheConversationOfTheNextTurn() {
        let cache = PromptCache(budget: Int.max)
        cache.store(Self.entry(tokens: Array(0..<40), lastUse: 0))
        cache.store(Self.entry(tokens: Array(100..<140), lastUse: 1))
        #expect(cache.shed(for: Array(0..<50)) == 1)
        #expect(cache.entries.map(\.tokens.first) == [0])
        cache.store(Self.entry(tokens: Array(100..<140), lastUse: 2))
        #expect(cache.shed(for: Array(200..<250)) == 1)
        #expect(cache.entries.map(\.tokens.first) == [100])
    }

    /// A request makes room for the largest peak of the prompts before it, in proportion to the part of a step that it reads.
    @Test func makesRoomForTheMeasuredPeakOfAPrompt() {
        /// How many of two older conversations leave for a prompt of `tokens` tokens, after a prompt with a peak of 2 GiB in steps of 1,000 tokens.
        func moved(tokens: Int, measuredTokens: Int = 1000, readsNewImage: Bool = false) -> Int {
            let governor = EngineMemoryGovernor(
                backedTableBytes: 0, cacheBudgetBytes: 0, residentTokenLimit: nil, memoryGuard: .balanced,
                workingSetBytes: 20 << 30)
            governor.recordPromptPeak(
                peakMemory: 12 << 30, activeMemory: 10 << 30, newTokens: measuredTokens, stepTokens: 1000,
                readsNewImage: readsNewImage)
            // A smaller peak changes nothing.
            governor.recordPromptPeak(
                peakMemory: 11 << 30, activeMemory: 10 << 30, newTokens: measuredTokens, stepTokens: 1000,
                readsNewImage: readsNewImage)
            let cache = PromptCache(budget: Int.max)
            for start in [10_000, 20_000] { cache.store(Self.entry(tokens: Array(start..<start + 20), lastUse: start)) }
            // The ceiling is 19 GiB, so 1 GiB is left.
            return governor.makeRoomForRequest(
                prompt: RenderedPrompt(tokens: Array(0..<tokens), primedReasoning: false), key: nil, answerTokens: 0,
                cache: cache, hasDrafter: false, snapshotInterval: 0, activeMemory: 18 << 30)
        }
        #expect(moved(tokens: 5000) == 2)
        #expect(moved(tokens: 600) == 2)
        #expect(moved(tokens: 400) == 0)
        // A prompt shorter than a step does not show the peak.
        #expect(moved(tokens: 5000, measuredTokens: 999) == 0)
        // The peak of the image encoder takes no room from text.
        #expect(moved(tokens: 5000, readsNewImage: true) == 0)
    }

    /// A new conversation that shares a start with the last one may push it out when it only fits that way, but the next turn of a conversation keeps its own entry, also when that entry holds a long answer.
    @Test func aSharedStartDoesNotKeepAConversation() throws {
        /// A cache with one conversation: a prompt of 156 tokens and an answer of 100. A cache grows in steps of 256 tokens, so it holds no unused rows.
        func cacheWithOneConversation() -> PromptCache {
            let cache = PromptCache(budget: Int.max)
            let attention = KVCacheSimple()
            // Keys and values in one buffer would count once in the bytes of the entry, but twice in the bytes per token.
            _ = attention.update(keys: .zeros([1, 2, 256, 8]), values: .ones([1, 2, 256, 8]))
            eval(attention.state)
            let entry = PromptCache.Entry(layers: [attention])
            entry.tokens = Array(0..<256)
            entry.resumeLength = 156
            cache.store(entry)
            return cache
        }
        let few = Array(0..<2) + Array(500..<700)
        let many = Array(0..<100) + Array(500..<700)
        let next = Array(0..<160) + Array(500..<540)
        let bytes = cacheWithOneConversation().entries[0].bytes
        let perToken = bytes / 256

        #expect(cacheWithOneConversation().makeRoom(for: few, bytes: bytes / 2) == 1)
        #expect(cacheWithOneConversation().makeRoom(for: few, bytes: bytes) == 0)
        #expect(cacheWithOneConversation().makeRoom(for: next, bytes: bytes / 8) == 0)
        #expect(cacheWithOneConversation().makeRoom(for: few, answerTokens: 0, limit: 300) == 1)
        #expect(cacheWithOneConversation().makeRoom(for: few, answerTokens: 0, limit: 150) == 0)
        #expect(cacheWithOneConversation().makeRoom(for: next, answerTokens: 0, limit: 220) == 0)

        /// What a prompt needs in tokens, with and without the conversation in memory, and whether the conversation should leave when `available` tokens fit next to the margin.
        func check(_ prompt: [Int], available: Int) throws -> [Int] {
            let cache = cacheWithOneConversation()
            let governor = EngineMemoryGovernor(
                backedTableBytes: 0, cacheBudgetBytes: Int.max, residentTokenLimit: nil, memoryGuard: .balanced,
                workingSetBytes: nil)
            let need = try #require(
                governor.systemNeed(
                    of: RenderedPrompt(tokens: prompt, primedReasoning: false), key: nil, cache: cache,
                    hasDrafter: false, snapshotInterval: 0))
            let leaves = governor.shouldEvictLatest(
                for: need, available: MemoryBudget.margin + available * perToken, cache: cache)
            return [need.bytes / perToken, need.bytesWithoutReuse / perToken, leaves ? 1 : 0]
        }
        // A copy of the shared start counts once.
        #expect(try check(few, available: 0) == [202, 202, 1])
        #expect(try check(many, available: 44) == [300, 300, 1])
        // It would not fit without the conversation either.
        #expect(try check(many, available: 43) == [300, 300, 0])
        #expect(try check(next, available: 30) == [40, 200, 0])
    }

    /// The counters of an 8 GB M1 with Qwen3.5-0.8B loaded, from `vm_stat`. With the old reserve
    /// of 3 GB, about 0.1 GB was left, so every request moved its own cache out of memory.
    @Test func leavesRoomOnAnEightGigabyteMac() {
        let counters = MemoryBudget.Counters(
            freePages: 49_738, inactivePages: 116_634, purgeablePages: 155, speculativePages: 9_226,
            activePages: 109_603, pageSize: 16_384, mlxCacheBytes: 0, totalRAM: 8 << 30)
        // (49,738 + 116,634 + 155 + 9,226 + a quarter of 109,603) pages of 16 KiB, minus 1.5 GiB.
        #expect(MemoryBudget.availableBytes(counters, memoryGuard: .balanced) == 1_717_846_016)
        #expect(MemoryBudget.fits(neededBytes: 1 << 30, available: 1_717_846_016))
        // The same pages without any active memory, minus 2 GiB.
        #expect(MemoryBudget.availableBytes(counters, memoryGuard: .safe) == 732_053_504)
        // A reserve larger than the free memory gives nothing, not a negative number.
        let full = MemoryBudget.Counters(
            freePages: 1_000, inactivePages: 0, purgeablePages: 0, speculativePages: 0,
            activePages: 0, pageSize: 16_384, mlxCacheBytes: 0, totalRAM: 8 << 30)
        #expect(MemoryBudget.availableBytes(full, memoryGuard: .safe) == 0)
    }

    /// Moving every entry out of memory must not forget the memory per token, or the third
    /// attempt of the memory check would find no measurement and let any request in.
    @Test func keepsTheMemoryPerTokenWhenEveryEntryLeaves() {
        let cache = PromptCache(budget: Int.max)
        #expect(cache.bytesPerToken == nil)
        cache.store(Self.entry(tokens: Array(0..<40), lastUse: 0))
        let measured = cache.bytesPerToken
        #expect((measured ?? 0) > 0)
        #expect(cache.evictAll() == 1)
        #expect(cache.entries.isEmpty)
        #expect(cache.bytesPerToken == measured)
    }

    /// The tiers follow oMLX: reserves within their limits, and milder reactions as the tier rises.
    @Test func followsTheMemoryGuardTier() throws {
        let gigabyte = 1 << 30
        #expect(MemoryGuard.safe.reserveBytes(totalRAM: 8 * gigabyte) == 2 * gigabyte)
        #expect(MemoryGuard.safe.reserveBytes(totalRAM: 32 * gigabyte) == Int(Double(32 * gigabyte) * 0.15))
        #expect(MemoryGuard.safe.reserveBytes(totalRAM: 128 * gigabyte) == 12 * gigabyte)
        #expect(MemoryGuard.balanced.reserveBytes(totalRAM: 8 * gigabyte) == 3 * gigabyte / 2)
        #expect(MemoryGuard.balanced.reserveBytes(totalRAM: 32 * gigabyte) == Int(Double(32 * gigabyte) * 0.10))
        #expect(MemoryGuard.balanced.reserveBytes(totalRAM: 128 * gigabyte) == 6 * gigabyte)
        #expect(MemoryGuard.aggressive.reserveBytes(totalRAM: 8 * gigabyte) == gigabyte)
        #expect(MemoryGuard.aggressive.reserveBytes(totalRAM: 32 * gigabyte) == Int(Double(32 * gigabyte) * 0.05))
        #expect(MemoryGuard.aggressive.reserveBytes(totalRAM: 128 * gigabyte) == 3 * gigabyte)
        // A milder tier never keeps more memory free than a stricter one.
        for ram in [8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512] {
            let safe = MemoryGuard.safe.reserveBytes(totalRAM: ram * gigabyte)
            let balanced = MemoryGuard.balanced.reserveBytes(totalRAM: ram * gigabyte)
            let aggressive = MemoryGuard.aggressive.reserveBytes(totalRAM: ram * gigabyte)
            #expect(safe >= balanced && balanced >= aggressive, "\(ram) GB")
        }
        #expect(MemoryGuard.balanced.reaction(to: .critical, underLaunchd: true) == .exit)
        #expect(MemoryGuard.balanced.reaction(to: .critical, underLaunchd: false) == .shed)
        #expect(MemoryGuard.aggressive.reaction(to: .warning, underLaunchd: true) == .ignore)
        #expect(MemoryGuard.aggressive.reaction(to: .critical, underLaunchd: true) == .shed)
        #expect(MemoryGuard.off.reaction(to: .critical, underLaunchd: true) == .ignore)
        let configuration = try Configuration.resolve(
            values: ["model": "/m", "memory_guard": "aggressive"], flags: [:])
        #expect(configuration.memoryGuard == .aggressive)
        #expect(throws: ConfigurationError.self) {
            try Configuration.resolve(values: ["model": "/m", "memory_guard": "reckless"], flags: [:])
        }
    }

    /// Only new tokens count, and the margin keeps a prompt from using the last free memory.
    @Test func refusesOnlyWhatDoesNotFit() {
        let available = MemoryBudget.margin + 1000
        #expect(MemoryBudget.fits(tokens: 10, bytesPerToken: 100, available: available))
        #expect(!MemoryBudget.fits(tokens: 11, bytesPerToken: 100, available: available))
        let error = APIError.insufficientMemory(neededMB: 900, availableMB: 300)
        #expect(error.status == 503 && error.retryAfter == 30)
        #expect(APIError.memoryPressure.status == 503 && APIError.memoryPressure.retryAfter == 5)
    }

    /// The daemon's own unwired memory is excluded from the compressible share of `activePages` so
    /// unwired weights and prompt caches are not double-counted as memory macOS could compress.
    @Test func excludesDaemonUnwiredMemoryFromCompressibleActiveShare() {
        let gigabyte = 1 << 30
        let pageSize = 16_384
        // 8 GB Mac under balanced (reserve 1.5 GB, reclaimRatio 0.25): 1.2 GB free/inactive,
        // 4.0 GB active of which 3.2 GB is the daemon's own unwired weights and prompt caches.
        let countersWithDaemon = MemoryBudget.Counters(
            freePages: (1200 * 1024 * 1024) / pageSize,
            inactivePages: 0, purgeablePages: 0, speculativePages: 0,
            activePages: (4000 * 1024 * 1024) / pageSize,
            pageSize: pageSize, mlxCacheBytes: 0, totalRAM: 8 * gigabyte,
            daemonUnwiredBytes: 3200 * 1024 * 1024)
        // Only the remaining 800 MiB of other programs' active memory contributes 25% (200 MiB):
        // 1200 MiB + 200 MiB - 1536 MiB reserve = 0 MiB available (forcing a shed or refusal).
        #expect(MemoryBudget.availableBytes(countersWithDaemon, memoryGuard: .balanced) == 0)

        // Without subtracting the daemon's unwired memory, the same counters looked like 664 MiB free.
        var withoutExclusion = countersWithDaemon
        withoutExclusion.daemonUnwiredBytes = 0
        #expect(MemoryBudget.availableBytes(withoutExclusion, memoryGuard: .balanced) > 600 * 1024 * 1024)

        // Oversized daemonUnwiredBytes clamps cleanly at 0 rather than subtracting from free pages.
        var clamped = countersWithDaemon
        clamped.freePages = (2048 * 1024 * 1024) / pageSize
        clamped.daemonUnwiredBytes = 6000 * 1024 * 1024
        #expect(MemoryBudget.availableBytes(clamped, memoryGuard: .balanced) == 512 * 1024 * 1024)
    }
}
