import type { PluginCleanup } from "@getpaseo/plugin";
import type {
  PluginServerContext,
  PluginServerContribution,
} from "@getpaseo/plugin/server";
import type { ProviderConnection } from "@getpaseo/plugin/server/provider";
import { createRworkerProvider } from "./server/provider.js";

/**
 * Paseo server plugin entrypoint (`--server-only`).
 *
 * Registers the native `rworker` provider (plugin id `rworker-direct`). The provider owns at
 * most one long-lived `rworker serve --stdio` child per Paseo ProviderConnection and multiplexes
 * every session over that child's NDJSON protocol.
 */
export function contribute(server: PluginServerContext): PluginCleanup {
  const connections = new Set<ProviderConnection>();
  const provider = createRworkerProvider({
    onConnection: (connection) => {
      connections.add(connection);
    },
  });
  server.registerProvider(provider);
  return async () => {
    const snapshot = [...connections];
    connections.clear();
    await Promise.all(snapshot.map((connection) => connection.close().catch(() => {})));
  };
}

const contribution: PluginServerContribution = contribute;
export default contribution;
