namespace FunWithNPUConsole.WinML;

using System.Diagnostics;
using Betalgo.Ranul.OpenAI.ObjectModels.RequestModels;
using Microsoft.AI.Foundry.Local;
using Microsoft.Extensions.Logging;
using FoundryLogLevel = Microsoft.AI.Foundry.Local.LogLevel;

/// <summary>
/// Drives the stateless ("no history") chatbot using the IN-PROCESS (WinML)
/// architecture: onnxruntime-genai runs inside our own process via Windows ML,
/// so we are responsible for discovering and registering the execution providers
/// (including the OpenVINO NPU EP). All logic lives here so the DI/host wiring in
/// Program.cs stays thin and this can be refactored independently.
/// </summary>
public sealed class Runner
{
    private const string ModelAlias = "qwen2.5-7b";
    private const string SystemPrompt = "You are a helpful, concise assistant.";

    private readonly ILogger<Runner> _logger;

    public Runner(ILogger<Runner> logger) => _logger = logger;

    public async Task RunAsync(CancellationToken ct)
    {
        _logger.LogDebug("Runner starting. Model alias '{Alias}'.", ModelAlias);

        // IN-PROCESS architecture (WinML). Unlike the service-based sibling project, this
        // runs onnxruntime-genai inside our OWN process via Windows ML — so we are
        // responsible for loading the execution providers, including the OpenVINO NPU EP.
        // The injected logger is handed to the manager so its internal diagnostics flow
        // through the same console logging pipeline.
        _logger.LogInformation("Creating in-process Foundry Local manager (WinML)...");
        await FoundryLocalManager.CreateAsync(
            new Configuration
            {
                AppName = "FunWithNPUConsole_WinML",
                LogLevel = FoundryLogLevel.Debug
            },
            _logger);
        var manager = FoundryLocalManager.Instance;
        _logger.LogDebug("Manager instance acquired.");

        try
        {
            // 1. What execution providers does this machine expose to our process?
            _logger.LogInformation("Discovering execution providers...");
            var eps = manager.DiscoverEps().ToList();
            _logger.LogInformation("Discovered {Count} execution provider(s).", eps.Count);
            foreach (var ep in eps)
                _logger.LogInformation("  EP {Name} (registered: {Registered}).", ep.Name, ep.IsRegistered);

            // 2. Download + register them INTO THIS PROCESS. This is where the NPU
            //    (OpenVINO) execution provider gets pulled in — the focus of the article.
            //    Progress is logged at Debug, throttled to ~10% steps per EP to stay readable.
            _logger.LogInformation("Downloading & registering execution providers into this process...");
            var lastDecile = new Dictionary<string, int>();
            var epSw = Stopwatch.StartNew();
            await manager.DownloadAndRegisterEpsAsync((epName, percent) =>
            {
                var decile = (int)(percent / 10);
                if (!lastDecile.TryGetValue(epName, out var prev) || decile != prev)
                {
                    lastDecile[epName] = decile;
                    _logger.LogDebug("EP {Ep}: {Percent:F1}%", epName, percent);
                }
            });
            _logger.LogDebug("EP download/registration complete in {Elapsed} ms.", epSw.ElapsedMilliseconds);

            // 3. Pick the cached NPU variant of qwen2.5-7b (NPU first, then GPU, then CPU).
            _logger.LogDebug("Fetching catalog and cached models...");
            var catalog = await manager.GetCatalogAsync();
            var cached = await catalog.GetCachedModelsAsync();
            _logger.LogInformation("Cached models: {Models}",
                cached.Any() ? string.Join(", ", cached.Select(m => m.Id)) : "(none)");
            foreach (var m in cached)
                _logger.LogDebug("  cached model: {Id}.", m.Id);

            var model = cached
                .Where(m => m.Id.Contains(ModelAlias, StringComparison.OrdinalIgnoreCase))
                .OrderBy(m =>
                    m.Id.Contains("npu", StringComparison.OrdinalIgnoreCase) ? 0 :
                    m.Id.Contains("gpu", StringComparison.OrdinalIgnoreCase) ? 1 : 2)
                .FirstOrDefault();

            if (model is null)
            {
                _logger.LogInformation("No cached '{Alias}' variant; resolving from catalog.", ModelAlias);
                model = await catalog.GetModelAsync(ModelAlias)
                    ?? throw new Exception($"Model '{ModelAlias}' not found in the Foundry catalog.");
                _logger.LogInformation("Downloading variant {Id}...", model.Id);
                var lastDl = -1;
                await model.DownloadAsync(p =>
                {
                    var decile = (int)(p / 10);
                    if (decile != lastDl)
                    {
                        lastDl = decile;
                        _logger.LogDebug("Download {Id}: {Percent:F1}%", model.Id, p);
                    }
                });
                _logger.LogDebug("Download complete.");
            }
            else
            {
                _logger.LogDebug("Selected cached variant {Id}.", model.Id);
            }

            _logger.LogInformation("Loading variant {Id} in-process...", model.Id);
            var loadSw = Stopwatch.StartNew();
            await model.LoadAsync();
            _logger.LogInformation("Loaded {Id} in {Elapsed} ms.", model.Id, loadSw.ElapsedMilliseconds);

            _logger.LogDebug("Acquiring chat client...");
            var chatClient = await model.GetChatClientAsync();
            _logger.LogDebug("Chat client ready.");

            Console.WriteLine("\nChatbot ready (no history, in-process WinML). Type 'exit' or press Enter on an empty line to quit.\n");

            var turn = 0;
            while (true)
            {
                Console.Write("You: ");
                var input = Console.ReadLine();
                if (string.IsNullOrWhiteSpace(input) ||
                    input.Equals("exit", StringComparison.OrdinalIgnoreCase) ||
                    input.Equals("quit", StringComparison.OrdinalIgnoreCase))
                {
                    _logger.LogDebug("Exit requested (input: {Input}).", input is null ? "<null>" : $"'{input}'");
                    break;
                }

                turn++;
                _logger.LogDebug("Turn {Turn}: received input ({Length} chars).", turn, input.Length);

                // No history: every turn sends only the system prompt and the current message.
                var messages = new List<ChatMessage>
                {
                    new() { Role = "system", Content = SystemPrompt },
                    new() { Role = "user", Content = input }
                };
                _logger.LogDebug("Turn {Turn}: sending {Count} messages (no history).", turn, messages.Count);

                Console.Write("Bot: ");
                var turnSw = Stopwatch.StartNew();
                var chunks = 0;
                var chars = 0;
                await foreach (var chunk in chatClient.CompleteChatStreamingAsync(messages, ct))
                {
                    var text = chunk.Choices[0].Message.Content;
                    chunks++;
                    chars += text?.Length ?? 0;
                    Console.Write(text);
                    Console.Out.Flush();
                }
                turnSw.Stop();
                Console.WriteLine("\n");
                _logger.LogDebug("Turn {Turn}: completed in {Elapsed} ms ({Chunks} chunks, {Chars} chars).",
                    turn, turnSw.ElapsedMilliseconds, chunks, chars);
            }
        }
        finally
        {
            _logger.LogDebug("Disposing manager.");
            manager.Dispose();
            _logger.LogDebug("Runner finished.");
        }
    }
}
