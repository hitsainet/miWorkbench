---
sidebar_position: 10
title: "Connect a client"
description: "Connect Claude Code, Codex or claude.ai to miWorkbench's MCP server with one Approve, and revoke it later"
---

# Connect a client

An AI client (Claude Code, Codex, claude.ai) connects to miWorkbench's MCP server by asking you once. You approve it in
the **Approvals** page; nothing is copied or pasted. You see every connected client, and revoke any of them, in the
**Connected clients** page.

## Connect

1. Add the server to the client by its https address, `https://<your MCP host>/mcp`. For example, in Claude Code:
   `claude mcp add --transport http miworkbench https://<your MCP host>/mcp`.
2. The client opens a browser page, **Waiting for approval**. It names the client, where it is connecting from and the
   address the sign-in returns to.
3. In miWorkbench, open **Approvals**. The request reads like "Codex on 10.0.0.20 wants to use miWorkbench's tools".
   Check the name and the address, then **Approve** (or **Reject**). A request you do not decide expires after
   10 minutes.
4. The waiting page continues by itself and the client is connected. It renews its own access; you do not approve again
   unless you revoke it.

A red warning on the request means the sign-in returns to an address that is not on the client's own computer (for
example claude.ai's). Approve it only if you started that connection yourself.

After a rejection, the same client cannot ask again for 10 minutes.

## Use the https address, also on the LAN

Sign-in works only over https, so it runs on the MCP host's https name. A plain-http LAN name for the same
server does not offer it: on those, a client still uses the
existing server token or a per-client key (below). On the LAN, use the https name too.

## Connected clients

The **Connected clients** page, beside Approvals, lists each client you approved: its name, where it signs in, who
approved it and when, when it last called and from where, and whether it is a sign-in (OAuth) client or a key.

**Revoke** ends every credential of that client at once: its next call is refused. Other clients keep working. A
client that is revoked must ask again to reconnect.

A client is also revoked by itself, as a precaution, when an old credential of it is used a second time (a sign-in code
or a renewal token that was already spent). Its row says so.

## A client that cannot connect itself

Some clients cannot run the sign-in. On the Connected clients page choose **Add a client that cannot connect itself**,
name the client, and **Make the key**. The key is shown **once**: copy it then, and give it to the client as
`Authorization: Bearer <key>`. miWorkbench keeps only a fingerprint of it, so nobody can read it again. A key works on
every address of the server and is revoked like any client.

## Agents cannot approve

An AI agent can never approve or reject a connection, list connected clients, revoke one or make a key: those are
yours, in miWorkbench's pages. No MCP tool does any of them.

## The old server token

The shared server token still works for now. Every use is counted, with the address and client that used it, and shown
in the MCP server's health answer (`legacy_mcp_token`), so you can see when nothing uses it any more. It will be
removed in a later release.
