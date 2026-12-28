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

    /// With streamed experts, a prompt step grows only as far as the GPU working set and the free memory allow, and the pool of freed buffers stays small.
    @Test func streamedPromptStepsFollowTheFreeMemory() {
        func governor(streamsExperts: Bool, memoryGuard: MemoryGuard = .balanced) -> EngineMemoryGovernor {
            EngineMemoryGovernor(
                backedTableBytes: 4 << 30, cacheBudgetBytes: 1 << 30, residentTokenLimit: nil,
                memoryGuard: memoryGuard, streamsExperts: streamsExperts, workingSetBytes: 20 << 30)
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
