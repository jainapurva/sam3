"""SAM3 e2e inference with kernel and memory traces using new RoPE API."""
import os
import rope_shim  # noqa: F401 — patches F.apply_rotary_emb
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def run_inference(model, image_path, prompt="shoe"):
    processor = Sam3Processor(model, confidence_threshold=0.5)
    image = Image.open(image_path)
    inference_state = processor.set_image(image)
    processor.reset_all_prompts(inference_state)
    output = processor.set_text_prompt(state=inference_state, prompt=prompt)
    masks = output["masks"]
    scores = output["scores"]
    print(f"  Prompt: '{prompt}' -> {len(masks)} mask(s), scores: {[f'{s:.3f}' for s in scores]}")
    return masks, scores


def capture_kernel_trace(model, image_path, output_path):
    print("\n=== Kernel Trace ===")
    processor = Sam3Processor(model, confidence_threshold=0.5)
    image = Image.open(image_path)

    # Warmup
    inference_state = processor.set_image(image)
    processor.reset_all_prompts(inference_state)
    processor.set_text_prompt(state=inference_state, prompt="shoe")
    torch.cuda.synchronize()

    # Profile
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        with_stack=True,
    ) as prof:
        inference_state = processor.set_image(image)
        processor.reset_all_prompts(inference_state)
        processor.set_text_prompt(state=inference_state, prompt="shoe")
        torch.cuda.synchronize()

    prof.export_chrome_trace(output_path)
    print(f"  Kernel trace saved to: {output_path}")

    print("\n  Top CUDA ops:")
    events = prof.key_averages()
    events = sorted(events, key=lambda e: e.device_time_total, reverse=True)
    for e in events[:20]:
        if e.device_time_total > 0:
            print(f"    {e.key:<60s} CUDA: {e.device_time_total/1000:.3f}ms  count={e.count}")

    print("\n  RoPE-related ops (rotary/rotate/polar/complex):")
    for e in events:
        key_lower = e.key.lower()
        if any(k in key_lower for k in ["rotar", "rotate", "polar", "complex", "view_as_complex", "view_as_real"]):
            print(f"    {e.key:<60s} CUDA: {e.device_time_total/1000:.3f}ms  count={e.count}")


def capture_memory_trace(model, image_path, output_path):
    print("\n=== Memory Trace ===")
    processor = Sam3Processor(model, confidence_threshold=0.5)
    image = Image.open(image_path)

    # Warmup
    inference_state = processor.set_image(image)
    processor.reset_all_prompts(inference_state)
    processor.set_text_prompt(state=inference_state, prompt="shoe")
    torch.cuda.synchronize()

    # Record memory
    torch.cuda.memory._record_memory_history(max_entries=100000)
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()

    inference_state = processor.set_image(image)
    processor.reset_all_prompts(inference_state)
    processor.set_text_prompt(state=inference_state, prompt="shoe")
    torch.cuda.synchronize()

    mem_peak = torch.cuda.max_memory_allocated()
    mem_after = torch.cuda.memory_allocated()

    try:
        torch.cuda.memory._dump_snapshot(output_path)
        print(f"  Memory snapshot saved to: {output_path}")
    except Exception as e:
        print(f"  Memory snapshot save failed: {e}")

    torch.cuda.memory._record_memory_history(enabled=None)

    print(f"  Memory before: {mem_before / 1e6:.1f} MB")
    print(f"  Memory peak:   {mem_peak / 1e6:.1f} MB")
    print(f"  Memory after:  {mem_after / 1e6:.1f} MB")
    print(f"  Delta (peak - before): {(mem_peak - mem_before) / 1e6:.1f} MB")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    sam3_root = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(sam3_root, "assets", "images", "test_image.jpg")
    output_dir = os.path.join(sam3_root, "trace_outputs")
    os.makedirs(output_dir, exist_ok=True)

    print("Loading SAM3 model...")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model = build_sam3_image_model()

        print("\n=== Basic Inference ===")
        masks, scores = run_inference(model, image_path, prompt="shoe")
        masks2, scores2 = run_inference(model, image_path, prompt="person")

        capture_kernel_trace(
            model, image_path,
            os.path.join(output_dir, "kernel_trace_new_rope.json")
        )

        capture_memory_trace(
            model, image_path,
            os.path.join(output_dir, "memory_trace_new_rope.pickle")
        )

    print("\n=== DONE ===")
