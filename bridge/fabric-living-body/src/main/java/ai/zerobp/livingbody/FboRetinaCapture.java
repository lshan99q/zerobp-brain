package ai.zerobp.livingbody;

import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gl.Framebuffer;
import org.lwjgl.BufferUtils;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL15;
import org.lwjgl.opengl.GL21;
import org.lwjgl.opengl.GL30;

import java.nio.ByteBuffer;

/**
 * Pure raw OpenGL framebuffer retina capture.
 * Uses double-buffered PBO async readback when enabled (with automatic sync fallback),
 * flips OpenGL Y axis, crops center fovea (default 192x192 at 720p), downsamples periphery
 * (128x72), and computes int8 frame luminance delta.
 */
public final class FboRetinaCapture {
    private int fbW = 0;
    private int fbH = 0;
    private int foveaW = 0;
    private int foveaH = 0;
    private int periphW = 0;
    private int periphH = 0;

    private byte[] foveaChw = new byte[0];
    private byte[] periphChw = new byte[0];
    private byte[] deltaHw = new byte[0];
    private int[] prevLum = new int[0];
    private boolean hasPrevLum = false;
    private boolean hasValidFrame = false;

    private ByteBuffer directRgbBuf = null;
    private final int[] pbos = new int[]{0, 0};
    private int pboIndex = 0;
    private boolean pboPrimed = false;
    private boolean pboAvailable = true;
    private int pboByteSize = 0;

    public int getFoveaW() { return foveaW; }
    public int getFoveaH() { return foveaH; }
    public int getPeriphW() { return periphW; }
    public int getPeriphH() { return periphH; }
    public int getFbW() { return fbW; }
    public int getFbH() { return fbH; }
    public byte[] getFoveaChw() { return foveaChw; }
    public byte[] getPeriphChw() { return periphChw; }
    public byte[] getDeltaHw() { return deltaHw; }
    public boolean hasValidFrame() { return hasValidFrame; }

    private void releasePbos() {
        if (pbos[0] != 0) {
            GL15.glDeleteBuffers(pbos[0]);
            pbos[0] = 0;
        }
        if (pbos[1] != 0) {
            GL15.glDeleteBuffers(pbos[1]);
            pbos[1] = 0;
        }
        pboPrimed = false;
        pboByteSize = 0;
    }

    private void ensureBuffers(int w, int h, BodyConfig cfg) {
        int fov = Math.max(16, Math.min(Math.min(w, h), Math.round(h * (cfg.foveaBaseSize / 720.0f))));
        int pw = Math.min(w, cfg.periphWidth);
        int ph = Math.min(h, cfg.periphHeight);
        int neededRgb = w * h * 3;

        if (w != fbW || h != fbH || fov != foveaW || pw != periphW || ph != periphH) {
            fbW = w;
            fbH = h;
            foveaW = fov;
            foveaH = fov;
            periphW = pw;
            periphH = ph;
            foveaChw = new byte[3 * foveaW * foveaH];
            periphChw = new byte[3 * periphW * periphH];
            deltaHw = new byte[periphW * periphH];
            prevLum = new int[periphW * periphH];
            hasPrevLum = false;
            directRgbBuf = BufferUtils.createByteBuffer(neededRgb);
            releasePbos();
        }

        if (cfg.usePbo && pboAvailable && pboByteSize != neededRgb) {
            try {
                pbos[0] = GL15.glGenBuffers();
                pbos[1] = GL15.glGenBuffers();
                for (int id : pbos) {
                    GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, id);
                    GL15.glBufferData(GL21.GL_PIXEL_PACK_BUFFER, neededRgb, GL15.GL_STREAM_READ);
                }
                GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, 0);
                pboByteSize = neededRgb;
                pboIndex = 0;
                pboPrimed = false;
            } catch (Throwable t) {
                releasePbos();
                pboAvailable = false;
            }
        }
    }

    public void capture(MinecraftClient client, BodyConfig cfg) {
        Framebuffer fbo = client.getFramebuffer();
        if (fbo == null || fbo.textureWidth <= 0 || fbo.textureHeight <= 0) {
            return;
        }
        int w = fbo.textureWidth;
        int h = fbo.textureHeight;
        ensureBuffers(w, h, cfg);

        int prevReadFbo = GL11.glGetInteger(GL30.GL_READ_FRAMEBUFFER_BINDING);
        int prevPackAlign = GL11.glGetInteger(GL11.GL_PACK_ALIGNMENT);
        GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, fbo.fbo);
        GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, 1);

        boolean extracted = false;
        if (cfg.usePbo && pboAvailable && pbos[0] != 0 && pbos[1] != 0) {
            int cur = pboIndex;
            int next = 1 - pboIndex;
            // Initiate async GPU->PBO pack for current frame
            GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, pbos[cur]);
            GL11.glReadPixels(0, 0, w, h, GL11.GL_RGB, GL11.GL_UNSIGNED_BYTE, 0L);

            if (pboPrimed) {
                // Read back previous frame from next PBO without stalling current render
                GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, pbos[next]);
                ByteBuffer mapped = GL15.glMapBuffer(GL21.GL_PIXEL_PACK_BUFFER, GL15.GL_READ_ONLY);
                if (mapped != null) {
                    try {
                        extractFromGlRgb(mapped, w, h);
                        extracted = true;
                    } finally {
                        GL15.glUnmapBuffer(GL21.GL_PIXEL_PACK_BUFFER);
                    }
                }
            } else {
                // First frame: map immediately so tick 0 has valid pixels
                ByteBuffer mapped = GL15.glMapBuffer(GL21.GL_PIXEL_PACK_BUFFER, GL15.GL_READ_ONLY);
                if (mapped != null) {
                    try {
                        extractFromGlRgb(mapped, w, h);
                        extracted = true;
                    } finally {
                        GL15.glUnmapBuffer(GL21.GL_PIXEL_PACK_BUFFER);
                    }
                }
                pboPrimed = true;
            }
            GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, 0);
            pboIndex = next;
        }

        if (!extracted) {
            directRgbBuf.clear();
            GL11.glReadPixels(0, 0, w, h, GL11.GL_RGB, GL11.GL_UNSIGNED_BYTE, directRgbBuf);
            extractFromGlRgb(directRgbBuf, w, h);
        }

        GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, prevPackAlign);
        GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, prevReadFbo);
        hasValidFrame = true;
    }

    private void extractFromGlRgb(ByteBuffer rgb, int w, int h) {
        int rowStride = w * 3;

        // 1) Center fovea crop (CHW uint8 RGB, Y-flipped from OpenGL bottom-left origin)
        int x0 = (w - foveaW) / 2;
        int y0 = (h - foveaH) / 2;
        int fovPlane = foveaW * foveaH;
        int fovGOff = fovPlane;
        int fovBOff = fovPlane * 2;
        for (int dy = 0; dy < foveaH; dy++) {
            int topY = y0 + dy;
            int glY = h - 1 - topY;
            int srcRow = glY * rowStride + x0 * 3;
            int dstRow = dy * foveaW;
            for (int dx = 0; dx < foveaW; dx++) {
                int si = srcRow + dx * 3;
                int di = dstRow + dx;
                foveaChw[di] = rgb.get(si);
                foveaChw[fovGOff + di] = rgb.get(si + 1);
                foveaChw[fovBOff + di] = rgb.get(si + 2);
            }
        }

        // 2) Full-field periphery downsample (CHW uint8 RGB) + int8 luminance delta (HW)
        int perPlane = periphW * periphH;
        int perGOff = perPlane;
        int perBOff = perPlane * 2;
        for (int py = 0; py < periphH; py++) {
            int topY = (int) (((py + 0.5) * h) / periphH);
            if (topY >= h) topY = h - 1;
            int glY = h - 1 - topY;
            int srcRow = glY * rowStride;
            int dstRow = py * periphW;
            for (int px = 0; px < periphW; px++) {
                int sx = (int) (((px + 0.5) * w) / periphW);
                if (sx >= w) sx = w - 1;
                int si = srcRow + sx * 3;
                byte rb = rgb.get(si);
                byte gb = rgb.get(si + 1);
                byte bb = rgb.get(si + 2);
                int di = dstRow + px;
                periphChw[di] = rb;
                periphChw[perGOff + di] = gb;
                periphChw[perBOff + di] = bb;

                int r = rb & 0xFF;
                int g = gb & 0xFF;
                int b = bb & 0xFF;
                int lum = (77 * r + 150 * g + 29 * b) >> 8;
                if (hasPrevLum) {
                    int diff = Math.round(((lum - prevLum[di]) * 127.0f) / 255.0f);
                    if (diff > 127) diff = 127;
                    if (diff < -127) diff = -127;
                    deltaHw[di] = (byte) diff;
                } else {
                    deltaHw[di] = 0;
                }
                prevLum[di] = lum;
            }
        }
        hasPrevLum = true;
    }
}
