namespace FunWithNPUConsole;

using System.ClientModel;
using System.Diagnostics;
using Microsoft.AI.Foundry.Local;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.Logging;
using OpenAI;

/// <summary>
/// Drives the stateless ("no history") chatbot against the locally installed
/// Foundry Local service over its OpenAI-compatible HTTP endpoint.
/// All logic lives here (rather than in top-level statements) so it can be
/// unit-tested and refactored independently of the DI/host wiring in Program.cs.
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

        // Connect to the locally installed Foundry Local service and talk to it over its
        // OpenAI-compatible HTTP endpoint. (We deliberately avoid the newer in-process
        // SDK whose bundled runtime emits degenerate "!!!!" output for this model.)
        // StartModelAsync starts the service, downloads the model if needed, and loads it.
        // device: null lets Foundry pick the best available target (NPU / GPU / CPU).
        _logger.LogInformation("Starting Foundry Local and loading '{Alias}' (downloads if not cached)...", ModelAlias);
        var startSw = Stopwatch.StartNew();
        var manager = await FoundryLocalManager.StartModelAsync(ModelAlias, null, ct);
        _logger.LogDebug("StartModelAsync completed in {Elapsed} ms.", startSw.ElapsedMilliseconds);

        try
        {
            _logger.LogInformation("Service endpoint: {Endpoint}", manager.Endpoint);
            _logger.LogDebug("API key present: {HasKey}.", !string.IsNullOrEmpty(manager.ApiKey));

            _logger.LogDebug("Listing cached models...");
            var cached = await manager.ListCachedModelsAsync(ct);
            _logger.LogInformation("Cached models: {Models}",
                cached.Any() ? string.Join(", ", cached.Select(m => m.ModelId)) : "(none)");
            foreach (var m in cached)
                _logger.LogDebug("  cached model: {Id} (runtime {Runtime}).", m.ModelId, m.Runtime);

            _logger.LogDebug("Resolving model info for alias '{Alias}'...", ModelAlias);
            var model = await manager.GetModelInfoAsync(ModelAlias, null, ct)
                ?? throw new Exception($"Model '{ModelAlias}' not found in the Foundry catalog.");
            _logger.LogInformation("Using model {Id} (runtime {Runtime}).", model.ModelId, model.Runtime);

            // Local service may not require a key; fall back to a placeholder if empty.
            var apiKey = string.IsNullOrEmpty(manager.ApiKey) ? "not-needed" : manager.ApiKey;
            _logger.LogDebug("Building OpenAI chat client for {Id} at {Endpoint}.", model.ModelId, manager.Endpoint);
            IChatClient chatClient = new OpenAIClient(
                    new ApiKeyCredential(apiKey),
                    new OpenAIClientOptions { Endpoint = manager.Endpoint })
                .GetChatClient(model.ModelId)
                .AsIChatClient();
            _logger.LogDebug("Chat client ready.");

            Console.WriteLine("\nChatbot ready (no history). Type 'exit' or press Enter on an empty line to quit.\n");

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
                    new(ChatRole.System, SystemPrompt),
                    new(ChatRole.User, input)
                };
                _logger.LogDebug("Turn {Turn}: sending {Count} messages (no history).", turn, messages.Count);

                Console.Write("Bot: ");
                var turnSw = Stopwatch.StartNew();
                var chunks = 0;
                var chars = 0;
                await foreach (var update in chatClient.GetStreamingResponseAsync(messages, cancellationToken: ct))
                {
                    chunks++;
                    chars += update.Text?.Length ?? 0;
                    Console.Write(update.Text);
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
            _logger.LogDebug("Disposing Foundry Local manager.");
            manager.Dispose();
            _logger.LogDebug("Runner finished.");
        }
    }
}
