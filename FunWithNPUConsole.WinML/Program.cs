using FunWithNPUConsole.WinML;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

// Compose the dependency-injection container. Console logging (Debug level) and the
// Runner are registered here; all application logic lives in Runner so the two can be
// refactored independently later.
var services = new ServiceCollection();

services.AddLogging(builder => builder
    .AddSimpleConsole(options =>
    {
        options.SingleLine = true;
        options.TimestampFormat = "HH:mm:ss.fff ";
    })
    .SetMinimumLevel(LogLevel.Debug));

services.AddSingleton<Runner>();

await using var provider = services.BuildServiceProvider();

var runner = provider.GetRequiredService<Runner>();
await runner.RunAsync(CancellationToken.None);
