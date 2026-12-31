package ai.zerobp.livingbody.mixin;

import net.minecraft.client.MinecraftClient;
import net.minecraft.client.world.ClientWorld;
import net.minecraft.world.tick.TickManager;
import org.jetbrains.annotations.Nullable;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Synchronizes client tick pacing with server /tick rate in Hyperbolic Time Chamber mode.
 * Vanilla Minecraft 1.21.1 clamps client ticks to Math.max(50ms, tickManager.getMillisPerTick()),
 * which caps the client at 20 TPS even when the server runs at 100 TPS (5x).
 * This mixin allows 1:1 lockstep with server tick speed above 20 TPS while returning to 20 TPS
 * immediately whenever /tick rate 20 is active.
 */
@Mixin(MinecraftClient.class)
public class MinecraftClientTickMixin {
    @Shadow @Nullable public ClientWorld world;

    @Inject(method = "getTargetMillisPerTick", at = @At("HEAD"), cancellable = true)
    private void livingBody$unlockHighTickRate(float millis, CallbackInfoReturnable<Float> cir) {
        ClientWorld w = this.world;
        if (w != null) {
            TickManager tm = w.getTickManager();
            if (tm.shouldTick()) {
                float mpt = tm.getMillisPerTick();
                if (mpt > 0.0f) {
                    cir.setReturnValue(mpt);
                }
            }
        }
    }
}
