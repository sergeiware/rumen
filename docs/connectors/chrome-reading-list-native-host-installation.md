# Chrome Reading List connector installation

The Batch-1 host accepts only the stable extension ID
`kcmhpnajmplpnlajfagepopcglodhgla`. It does not open a local network listener.

1. Install rumen so `scripts/chrome-reading-list-native-host` can import its package.
2. Copy `native-messaging/com.rumen.chrome_reading_list.json.template` to Chrome's
   platform-native-messaging-host directory and replace only
   `__RUMEN_CHROME_READING_LIST_NATIVE_HOST_PATH__` with the absolute path to the executable.
3. Configure the same absolute inbox path under an enabled `chrome_reading_list` source. Rumen's normal
   `rumen run` ingestion then consumes the host-written snapshot as `chrome_reading_list:<profile>`.
   The host creates its parent directory with private permissions and writes snapshot files atomically.
4. The unpacked extension package is `chrome-reading-list-extension/`. It requires Chrome 120 or
   later and uses only `readingList`, `alarms`, native-messaging, and extension-local storage
   permissions. Its service worker reads the list on browser startup and every 30 minutes.

On Linux, Chrome reads user manifests from
`~/.config/google-chrome/NativeMessagingHosts/`; Chromium uses its corresponding configuration
directory. Reinstall the manifest after moving the executable, and remove it when uninstalling the
host.

The repository does not install the extension into any Chrome profile. Loading it into a real profile
and reviewing its permissions remains a separate, explicit operator authorization. The automated
fixture test exercises an unpacked service-worker mock through this host without using profile data.
