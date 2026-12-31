package ai.zerobp.livingbody;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;

public class BodyConfig {
    public String brainHost = "127.0.0.1";
    public int brainPort = 19100;
    public String serverHost = "127.0.0.1";
    public int serverPort = 25565;
    public int renderWidth = 1280;
    public int renderHeight = 720;
    public int foveaBaseSize = 192;
    public int periphWidth = 128;
    public int periphHeight = 72;
    public float maxYawDeg = 4.5f;
    public float maxPitchDeg = 3.0f;
    public int socketTimeoutMs = 500;
    public boolean autoConnect = true;
    public boolean autoRespawn = true;
    public boolean usePbo = true;

    private long lastModifiedMs = -1L;

    public static BodyConfig loadOrCreate(Path path) {
        BodyConfig cfg = new BodyConfig();
        if (!Files.exists(path)) {
            cfg.saveDefaults(path);
        }
        cfg.reloadIfChanged(path);
        return cfg;
    }

    public void saveDefaults(Path path) {
        Properties p = new Properties();
        p.setProperty("brain.host", brainHost);
        p.setProperty("brain.port", Integer.toString(brainPort));
        p.setProperty("server.host", serverHost);
        p.setProperty("server.port", Integer.toString(serverPort));
        p.setProperty("render.width", Integer.toString(renderWidth));
        p.setProperty("render.height", Integer.toString(renderHeight));
        p.setProperty("fovea.base_size", Integer.toString(foveaBaseSize));
        p.setProperty("periph.width", Integer.toString(periphWidth));
        p.setProperty("periph.height", Integer.toString(periphHeight));
        p.setProperty("max.yaw.deg", Float.toString(maxYawDeg));
        p.setProperty("max.pitch.deg", Float.toString(maxPitchDeg));
        p.setProperty("socket.timeout.ms", Integer.toString(socketTimeoutMs));
        p.setProperty("auto.connect", Boolean.toString(autoConnect));
        p.setProperty("auto.respawn", Boolean.toString(autoRespawn));
        p.setProperty("capture.use_pbo", Boolean.toString(usePbo));
        try {
            Files.createDirectories(path.getParent());
            try (OutputStream os = Files.newOutputStream(path)) {
                p.store(os, "ZeroBP LivingBodyMod Configuration (pure raw sensory/motor, WP-2.1)");
            }
        } catch (IOException ignored) {
        }
    }

    public boolean reloadIfChanged(Path path) {
        try {
            if (!Files.exists(path)) return false;
            long mtime = Files.getLastModifiedTime(path).toMillis();
            if (mtime == lastModifiedMs) return false;
            lastModifiedMs = mtime;
            Properties p = new Properties();
            try (InputStream is = Files.newInputStream(path)) {
                p.load(is);
            }
            brainHost = p.getProperty("brain.host", brainHost).trim();
            brainPort = parseInt(p.getProperty("brain.port"), brainPort);
            serverHost = p.getProperty("server.host", serverHost).trim();
            serverPort = parseInt(p.getProperty("server.port"), serverPort);
            renderWidth = Math.max(64, parseInt(p.getProperty("render.width"), renderWidth));
            renderHeight = Math.max(64, parseInt(p.getProperty("render.height"), renderHeight));
            foveaBaseSize = Math.max(16, parseInt(p.getProperty("fovea.base_size"), foveaBaseSize));
            periphWidth = Math.max(16, parseInt(p.getProperty("periph.width"), periphWidth));
            periphHeight = Math.max(16, parseInt(p.getProperty("periph.height"), periphHeight));
            maxYawDeg = parseFloat(p.getProperty("max.yaw.deg"), maxYawDeg);
            maxPitchDeg = parseFloat(p.getProperty("max.pitch.deg"), maxPitchDeg);
            socketTimeoutMs = Math.max(50, parseInt(p.getProperty("socket.timeout.ms"), socketTimeoutMs));
            autoConnect = Boolean.parseBoolean(p.getProperty("auto.connect", Boolean.toString(autoConnect)));
            autoRespawn = Boolean.parseBoolean(p.getProperty("auto.respawn", Boolean.toString(autoRespawn)));
            usePbo = Boolean.parseBoolean(p.getProperty("capture.use_pbo", Boolean.toString(usePbo)));
            return true;
        } catch (IOException ignored) {
            return false;
        }
    }

    private static int parseInt(String s, int fallback) {
        if (s == null) return fallback;
        try {
            return Integer.parseInt(s.trim());
        } catch (NumberFormatException e) {
            return fallback;
        }
    }

    private static float parseFloat(String s, float fallback) {
        if (s == null) return fallback;
        try {
            return Float.parseFloat(s.trim());
        } catch (NumberFormatException e) {
            return fallback;
        }
    }
}
