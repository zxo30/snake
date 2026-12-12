import crypto from "node:crypto";
import express from "express";
import { createServer } from "node:http";
import { Server } from "socket.io";

const app = express();
const httpServer = createServer(app);
const io = new Server(httpServer, {
  cors: { origin: true, credentials: true },
  maxHttpBufferSize: 12 * 1024 * 1024
});

app.use(express.static(new URL("./web", import.meta.url).pathname));

const rooms = new Map();
const timers = new Map();

function publicRoom(room) {
  return {
    id: room.id,
    title: room.title,
    participants: [...room.participants.entries()].map(([socketId, participant]) => ({
      id: socketId,
      name: participant.name
    })),
    pose: room.pose,
    countdown: room.countdown,
    captures: room.captures
  };
}

function clearRoomTimer(roomId) {
  const timer = timers.get(roomId);
  if (timer) clearInterval(timer);
  timers.delete(roomId);
}

io.on("connection", socket => {
  socket.on("room:create", ({ name, partnerName, title }, acknowledge) => {
    const id = crypto.randomBytes(4).toString("hex").toUpperCase();
    const room = {
      id,
      title: title || "Together",
      createdAt: Date.now(),
      partnerName: partnerName || "",
      hostId: socket.id,
      participants: new Map([[socket.id, { name: name || "Partner 1" }]]),
      pose: 0,
      countdown: null,
      captures: {}
    };
    rooms.set(id, room);
    socket.join(id);
    acknowledge?.({ ok: true, room: publicRoom(room) });
  });

  socket.on("room:join", ({ roomId, name }, acknowledge) => {
    const id = String(roomId || "").trim().toUpperCase();
    const room = rooms.get(id);
    if (!room) return acknowledge?.({ ok: false, error: "This invitation room does not exist." });
    if (room.participants.size >= 2) return acknowledge?.({ ok: false, error: "This room already has two people." });
    room.participants.set(socket.id, { name: name || "Partner 2" });
    socket.join(id);
    io.to(id).emit("room:update", publicRoom(room));
    acknowledge?.({ ok: true, room: publicRoom(room) });
  });

  socket.on("room:begin", ({ roomId }, acknowledge) => {
    const room = rooms.get(String(roomId).toUpperCase());
    if (!room || room.pose >= 8) return;
    if (socket.id !== room.hostId) return acknowledge?.({ ok: false, error: "Only the room creator can start a pose." });
    clearRoomTimer(roomId);
    room.countdown = 3;
    io.to(roomId).emit("room:countdown", { pose: room.pose, value: 3 });
    timers.set(roomId, setInterval(() => {
      room.countdown -= 1;
      if (room.countdown > 0) {
        io.to(roomId).emit("room:countdown", { pose: room.pose, value: room.countdown });
      } else if (room.countdown === 0) {
        io.to(roomId).emit("room:countdown", { pose: room.pose, value: "CLICK!" });
        clearRoomTimer(roomId);
      }
    }, 700));
    acknowledge?.({ ok: true });
  });

  socket.on("room:capture", ({ roomId, pose, image }) => {
    const room = rooms.get(String(roomId).toUpperCase());
    if (!room || pose !== room.pose) return;
    room.captures[pose] ||= {};
    room.captures[pose][socket.id] = image;
  });

  socket.on("room:advance", ({ roomId }) => {
    const room = rooms.get(String(roomId).toUpperCase());
    if (!room) return;
    if (socket.id !== room.hostId) return;
    room.pose = Math.min(room.pose + 1, 8);
    room.countdown = null;
    io.to(roomId).emit("room:update", publicRoom(room));
  });

  socket.on("room:music", ({ roomId, event }) => {
    socket.to(String(roomId).toUpperCase()).emit("room:music", event);
  });

  socket.on("webrtc:signal", ({ roomId, signal }) => {
    socket.to(String(roomId).toUpperCase()).emit("webrtc:signal", { from: socket.id, signal });
  });

  socket.on("disconnect", () => {
    for (const [roomId, room] of rooms) {
      if (!room.participants.delete(socket.id)) continue;
      io.to(roomId).emit("room:update", publicRoom(room));
      if (room.participants.size === 0) {
        clearRoomTimer(roomId);
        rooms.delete(roomId);
      }
    }
  });
});

setInterval(() => {
  for (const [id, room] of rooms) {
    if (Date.now() - room.createdAt > 24 * 60 * 60 * 1000) rooms.delete(id);
  }
}, 60 * 1000);

const port = Number(process.env.PORT || 4173);
httpServer.listen(port, "0.0.0.0", () => {
  console.log(`Together photobooth running at http://localhost:${port}`);
});
