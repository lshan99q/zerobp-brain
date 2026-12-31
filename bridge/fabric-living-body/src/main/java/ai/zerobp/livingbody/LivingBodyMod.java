package ai.zerobp.livingbody;

import com.mojang.authlib.GameProfile;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.message.v1.ClientReceiveMessageEvents;
import net.fabricmc.fabric.api.client.rendering.v1.WorldRenderEvents;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gui.screen.DeathScreen;
import net.minecraft.client.gui.screen.DisconnectedScreen;
import net.minecraft.client.gui.screen.GameMenuScreen;
import net.minecraft.client.gui.screen.TitleScreen;
import net.minecraft.client.gui.screen.multiplayer.ConnectScreen;
import net.minecraft.client.gui.screen.multiplayer.MultiplayerScreen;
import net.minecraft.client.network.ClientPlayerEntity;
import net.minecraft.client.network.ServerAddress;
import net.minecraft.client.network.ServerInfo;
import net.minecraft.client.option.KeyBinding;
import net.minecraft.client.option.NarratorMode;
import net.minecraft.client.tutorial.TutorialStep;
import net.minecraft.util.math.MathHelper;
import net.minecraft.util.math.Vec3d;
import org.lwjgl.glfw.GLFW;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.file.Path;
import java.util.Arrays;

/**
 * LivingBodyMod — Pure raw biological sensory/motor Fabric 1.21.1 client bridge (WP-3B).
 * Strictly NO block ID reading, NO world coordinates, NO entity lists, NO pathfinding.
 * Auditory ear encodes ONLY peer chat proto-language words (self-filtered) into audio_fft[32].
 */
public final class LivingBodyMod implements ClientModInitializer {
    public static final Logger LOGGER = LoggerFactory.getLogger("LivingBodyMod");
    private static final float AUDIO_ECHO_DECAY = 0.85f;
    private static final long SPEAK_CLIENT_COOLDOWN_TICKS = 40L;

    private Path configPath;
    private BodyConfig cfg;
    private final FboRetinaCapture retina = new FboRetinaCapture();
    private final NerveProtocol protocol = new NerveProtocol();
    private final NerveClient nerve = new NerveClient();

    private final float[] audioEcho = new float[ProtoLang.VOCAB_SIZE];
    private final float[] audioSnapshot = new float[ProtoLang.VOCAB_SIZE];
    private final Object audioLock = new Object();
    private final float[] proprio = new float[8];
    private final float[] intero = new float[4];

    private long tickCounter = 0L;
    private long bodyTickId = 0L;
    private long lastConnectTick = -1000L;
    private long lastSpeakTick = -1000L;
    private float prevYaw = 0.0f;
    private float prevPitch = 0.0f;
    private boolean hasPrevAngles = false;
    private boolean optionsConfigured = false;
    private boolean wasAttackPressed = false;
    private boolean wasUsePressed = false;
    private double rttAccumMs = 0.0;
    private int rttCount = 0;

    @Override
    public void onInitializeClient() {
        configPath = FabricLoader.getInstance().getConfigDir().resolve("living_body.properties");
        cfg = BodyConfig.loadOrCreate(configPath);
        LOGGER.info("LivingBodyMod WP-3B initialized: brain={}:{}, server={}:{}, render={}x{}",
                cfg.brainHost, cfg.brainPort, cfg.serverHost, cfg.serverPort, cfg.renderWidth, cfg.renderHeight);

        // Peer player chat listener (strictly filters out self to prevent acoustic feedback)
        ClientReceiveMessageEvents.CHAT.register((message, signedMessage, sender, params, receptionTimestamp) -> {
            String selfName = getSelfUsername();
            if (sender != null && selfName != null && sender.getName().equalsIgnoreCase(selfName)) {
                return;
            }
            String raw = message != null ? message.getString() : "";
            ingestPeerChatLine(raw, sender, selfName);
        });

        // Also listen to formatted peer chat sent via server game messages (e.g. "<Tutor> 苹果")
        ClientReceiveMessageEvents.GAME.register((message, overlay) -> {
            if (overlay || message == null) return;
            String selfName = getSelfUsername();
            String raw = message.getString();
            ingestFormattedGameChat(raw, selfName);
        });

        WorldRenderEvents.END.register(context -> {
            MinecraftClient client = MinecraftClient.getInstance();
            if (client != null && client.player != null && !client.player.isDead()) {
                retina.capture(client, cfg);
            }
        });

        ClientTickEvents.END_CLIENT_TICK.register(this::onEndClientTick);
    }

    private static String getSelfUsername() {
        MinecraftClient client = MinecraftClient.getInstance();
        if (client == null) return null;
        if (client.player != null && client.player.getGameProfile() != null) {
            return client.player.getGameProfile().getName();
        }
        if (client.getSession() != null) {
            return client.getSession().getUsername();
        }
        return null;
    }

    private void ingestPeerChatLine(String raw, GameProfile sender, String selfName) {
        if (raw == null || raw.isEmpty()) return;
        String body = raw;
        if (raw.startsWith("<")) {
            int close = raw.indexOf('>');
            if (close > 1) {
                String speaker = raw.substring(1, close).trim();
                if (selfName != null && speaker.equalsIgnoreCase(selfName)) {
                    return;
                }
                body = raw.substring(close + 1).trim();
            }
        }
        int hits;
        synchronized (audioLock) {
            hits = ProtoLang.matchInto(body, audioEcho);
        }
        if (hits > 0) {
            LOGGER.info("Ear heard {} proto-word(s) from {}: {}",
                    hits, sender != null ? sender.getName() : "peer", body);
        }
    }

    private void ingestFormattedGameChat(String raw, String selfName) {
        if (raw == null || raw.length() < 4) return;
        String speaker = null;
        String body = null;
        if (raw.startsWith("<")) {
            int close = raw.indexOf('>');
            if (close > 1 && close + 1 < raw.length()) {
                speaker = raw.substring(1, close).trim();
                body = raw.substring(close + 1).trim();
            }
        } else if (raw.startsWith("[")) {
            int close = raw.indexOf(']');
            if (close > 1 && close + 1 < raw.length()) {
                speaker = raw.substring(1, close).trim();
                body = raw.substring(close + 1).trim();
            }
        }
        if (speaker == null || body == null || body.isEmpty()) return;
        // Strictly filter out self and generic server/system broadcasts
        if (selfName != null && speaker.equalsIgnoreCase(selfName)) return;
        if (speaker.equalsIgnoreCase("Server") || speaker.equalsIgnoreCase("Rcon")) return;
        int hits;
        synchronized (audioLock) {
            hits = ProtoLang.matchInto(body, audioEcho);
        }
        if (hits > 0) {
            LOGGER.info("Ear heard {} proto-word(s) from <{}>: {}", hits, speaker, body);
        }
    }

    private void configureHeadlessOptions(MinecraftClient client) {
        if (optionsConfigured) return;
        client.options.pauseOnLostFocus = false;
        client.options.getNarrator().setValue(NarratorMode.OFF);
        client.getTutorialManager().setStep(TutorialStep.NONE);
        if (client.getWindow() != null) {
            GLFW.glfwSetWindowSize(client.getWindow().getHandle(), cfg.renderWidth, cfg.renderHeight);
        }
        optionsConfigured = true;
    }

    private void releaseAllMuscles(MinecraftClient client) {
        client.options.forwardKey.setPressed(false);
        client.options.backKey.setPressed(false);
        client.options.leftKey.setPressed(false);
        client.options.rightKey.setPressed(false);
        client.options.jumpKey.setPressed(false);
        client.options.sneakKey.setPressed(false);
        client.options.attackKey.setPressed(false);
        client.options.useKey.setPressed(false);
        wasAttackPressed = false;
        wasUsePressed = false;
    }

    private void onEndClientTick(MinecraftClient client) {
        tickCounter++;
        configureHeadlessOptions(client);

        // Dynamic resolution & config hot-reload every 100 ticks
        if (tickCounter % 100 == 0 && cfg.reloadIfChanged(configPath)) {
            if (client.getWindow() != null) {
                GLFW.glfwSetWindowSize(client.getWindow().getHandle(), cfg.renderWidth, cfg.renderHeight);
            }
            LOGGER.info("Hot-reloaded living_body.properties: render={}x{}", cfg.renderWidth, cfg.renderHeight);
        }

        // Auto-connect to persistent server from title / disconnected screens
        if (cfg.autoConnect && (client.currentScreen instanceof TitleScreen
                || client.currentScreen instanceof DisconnectedScreen
                || client.currentScreen instanceof MultiplayerScreen)) {
            releaseAllMuscles(client);
            hasPrevAngles = false;
            if (tickCounter - lastConnectTick >= 60L) {
                lastConnectTick = tickCounter;
                String addrStr = cfg.serverHost + ":" + cfg.serverPort;
                ServerInfo info = new ServerInfo("LivingBrainCradle", addrStr, ServerInfo.ServerType.OTHER);
                LOGGER.info("Auto-connecting to persistent MC server {}...", addrStr);
                ConnectScreen.connect(client.currentScreen, client, ServerAddress.parse(addrStr), info, false, null);
            }
            return;
        }

        // Never stay stuck on ESC pause menu in headless 24x7 operation
        if (client.currentScreen instanceof GameMenuScreen) {
            client.setScreen(null);
        }

        ClientPlayerEntity player = client.player;
        if (player == null || client.world == null) {
            releaseAllMuscles(client);
            hasPrevAngles = false;
            synchronized (audioLock) {
                Arrays.fill(audioEcho, 0.0f);
            }
            return;
        }

        // Auto-respawn immediately on death for 24x7 continuity
        if (cfg.autoRespawn && (player.isDead() || client.currentScreen instanceof DeathScreen)) {
            releaseAllMuscles(client);
            player.requestRespawn();
            client.setScreen(null);
            hasPrevAngles = false;
            LOGGER.info("Auto-respawned LivingBrain body.");
            return;
        }

        if (!retina.hasValidFrame()) {
            retina.capture(client, cfg);
            if (!retina.hasValidFrame()) {
                return;
            }
        }

        // Collect strictly raw biological proprioception (8-dim, NO world XYZ coords)
        float yaw = player.getYaw();
        float pitch = player.getPitch();
        float dyaw = hasPrevAngles ? MathHelper.wrapDegrees(yaw - prevYaw) : 0.0f;
        float dpitch = hasPrevAngles ? (pitch - prevPitch) : 0.0f;
        prevYaw = yaw;
        prevPitch = pitch;
        hasPrevAngles = true;

        Vec3d vel = player.getVelocity();
        proprio[0] = clamp(pitch / 90.0f, -1.0f, 1.0f);
        proprio[1] = clamp(dyaw / 30.0f, -1.0f, 1.0f);
        proprio[2] = clamp(dpitch / 30.0f, -1.0f, 1.0f);
        proprio[3] = clamp((float) vel.x, -2.0f, 2.0f);
        proprio[4] = clamp((float) vel.y, -2.0f, 2.0f);
        proprio[5] = clamp((float) vel.z, -2.0f, 2.0f);
        proprio[6] = player.isOnGround() ? 1.0f : 0.0f;
        proprio[7] = (player.isTouchingWater() || player.isSubmergedInWater()) ? 1.0f : 0.0f;

        // Collect strictly raw biological interoception (4-dim: health, hunger, air, ambient light)
        float maxAir = Math.max(1.0f, (float) player.getMaxAir());
        intero[0] = clamp(player.getHealth() / 20.0f, 0.0f, 1.0f);
        intero[1] = clamp(player.getHungerManager().getFoodLevel() / 20.0f, 0.0f, 1.0f);
        intero[2] = clamp((float) player.getAir() / maxAir, 0.0f, 1.0f);
        intero[3] = clamp(client.world.getLightLevel(player.getBlockPos()) / 15.0f, 0.0f, 1.0f);

        // Snapshot and decay 32-dim auditory echo memory (0.85^t ~ 0.75s human echoic memory)
        synchronized (audioLock) {
            System.arraycopy(audioEcho, 0, audioSnapshot, 0, ProtoLang.VOCAB_SIZE);
            for (int i = 0; i < ProtoLang.VOCAB_SIZE; i++) {
                float next = audioEcho[i] * AUDIO_ECHO_DECAY;
                audioEcho[i] = (next < 1e-4f) ? 0.0f : next;
            }
        }

        bodyTickId++;
        byte[] frame = protocol.encodeSensoryFrame(
                bodyTickId,
                true,
                retina.getFoveaChw(),
                retina.getFoveaW(),
                retina.getFoveaH(),
                retina.getPeriphChw(),
                retina.getPeriphW(),
                retina.getPeriphH(),
                retina.getDeltaHw(),
                audioSnapshot,
                proprio,
                intero
        );

        long t0 = System.nanoTime();
        NerveProtocol.MotorCommand cmd = nerve.exchange(frame, cfg);
        double rttMs = (System.nanoTime() - t0) / 1_000_000.0;

        if (cmd == null) {
            releaseAllMuscles(client);
            return;
        }

        // Inject raw biological muscle output (gentle camera delta + raw key bindings only)
        float dYawDeg = clamp(cmd.dYaw, -1.0f, 1.0f) * cfg.maxYawDeg;
        float dPitchDeg = clamp(cmd.dPitch, -1.0f, 1.0f) * cfg.maxPitchDeg;
        player.setYaw(player.getYaw() + dYawDeg);
        player.setPitch(clamp(player.getPitch() + dPitchDeg, -89.0f, 89.0f));

        client.options.forwardKey.setPressed(cmd.moveFb > 0.20f);
        client.options.backKey.setPressed(cmd.moveFb < -0.20f);
        client.options.rightKey.setPressed(cmd.moveLr > 0.20f);
        client.options.leftKey.setPressed(cmd.moveLr < -0.20f);
        client.options.jumpKey.setPressed(cmd.jump > 0.50f);
        client.options.sneakKey.setPressed(cmd.sneak > 0.50f);

        // WP-3B: Rising-edge KeyBinding.onKeyPressed for single hits, block placing, and eating apples
        boolean nowAttack = cmd.attack > 0.55f;
        boolean nowUse = cmd.use > 0.55f;
        client.options.attackKey.setPressed(nowAttack);
        if (!wasAttackPressed && nowAttack) {
            KeyBinding.onKeyPressed(client.options.attackKey.getDefaultKey());
        }
        client.options.useKey.setPressed(nowUse);
        if (!wasUsePressed && nowUse) {
            KeyBinding.onKeyPressed(client.options.useKey.getDefaultKey());
        }
        wasAttackPressed = nowAttack;
        wasUsePressed = nowUse;

        // WP-3B: Vocal mouth output (speak matched proto-language word into public chat)
        if (cmd.speakWordId >= 0 && cmd.speakWordId < ProtoLang.VOCAB_SIZE
                && (tickCounter - lastSpeakTick) >= SPEAK_CLIENT_COOLDOWN_TICKS
                && player.networkHandler != null) {
            String word = ProtoLang.wordForId(cmd.speakWordId);
            if (word != null && !word.isEmpty()) {
                lastSpeakTick = tickCounter;
                player.networkHandler.sendChatMessage(word);
                LOGGER.info("Vocal mouth spoke word={} (id={}, gate={})",
                        word, cmd.speakWordId, String.format("%.3f", cmd.speakGate));
            }
        }

        rttAccumMs += rttMs;
        rttCount++;
        if (rttCount >= 200) {
            LOGGER.info("lockstep tick={} fb={}x{} fov={}x{} per={}x{} avg_rtt_ms={}",
                    bodyTickId,
                    retina.getFbW(), retina.getFbH(),
                    retina.getFoveaW(), retina.getFoveaH(),
                    retina.getPeriphW(), retina.getPeriphH(),
                    String.format("%.3f", rttAccumMs / rttCount));
            rttAccumMs = 0.0;
            rttCount = 0;
        }
    }

    private static float clamp(float v, float lo, float hi) {
        if (Float.isNaN(v) || Float.isInfinite(v)) return 0.0f;
        return Math.max(lo, Math.min(hi, v));
    }
}
