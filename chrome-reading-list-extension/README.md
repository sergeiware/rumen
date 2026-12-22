# Rumen Reading List extension

This unpacked Chrome extension sends Reading List snapshots to a local Rumen
native-messaging host. It requires Chrome 120 or later and runs on install,
browser startup and every 30 minutes. Extension-local storage holds the latest
acknowledged snapshot ID and delivery diagnostic.

```mermaid
flowchart TD
    chrome["Chrome Reading List"] -->|"Read on install, startup or timer"| extension["Extension service worker"]
    extension -->|"Send full snapshot"| host["Local native-messaging host"]
    host -->|"Validate and publish"| inbox[("Snapshot inbox")]
    inbox -->|"Read through configured adapter"| rumen["Rumen ingestion"]
```

Follow the [native-host installation guide](../docs/connectors/chrome-reading-list-native-host-installation.md)
before configuring the Rumen adapter. The extension requires a separate
installation.

For a test fixture, open `chrome://extensions`, enable Developer mode, choose
**Load unpacked**, and select this directory. Use a separate installation
authorization before installing in a real profile.
