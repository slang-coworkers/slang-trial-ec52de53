// Regression test: on the direct SPIR-V backend, `precise` on an entry-point output -- an
// `out` parameter, a field of the struct the entry point returns, or a struct-typed `out`
// parameter as a whole -- must decorate the floating-point ops that compute that output with
// `NoContraction`, even though no local variable in the body is `precise`. Entry-point
// legalization turns each such output into a global varying, and the qualifier must survive
// that step. A `groupshared precise` variable is covered by the same rule. Ops that compute
// separate outputs without `precise` stay contraction-eligible. The propagation is
// conservative: an op that reaches a `precise` output through a variable it shares with it
// -- another field of the same local struct, or another element of the `SV_ClipDistance`
// array -- may be decorated too.

//TEST:SIMPLE(filecheck=OUTPARAM): -target spirv-asm -entry outParam -stage vertex
//TEST:SIMPLE(filecheck=FIELD): -target spirv-asm -entry structField -stage vertex
//TEST:SIMPLE(filecheck=SWIZZLE): -target spirv-asm -entry swizzledWrite -stage vertex
//TEST:SIMPLE(filecheck=AGGREGATE): -target spirv-asm -entry aggregateOutParam -stage vertex
//TEST:SIMPLE(filecheck=CLIP): -target spirv-asm -entry clipDistances -stage vertex
//TEST:SIMPLE(filecheck=SHARED): -target spirv-asm -entry groupSharedVar -stage compute
//TEST:SIMPLE(filecheck=GLSL): -target glsl -entry aggregateOutParam -stage vertex

struct VSIn
{
    float3 pos : POSITION;
    float3 scale : SCALE;
    float3 offset : OFFSET;
};

void outParam(VSIn input, out precise float4 outPos: SV_Position, out float4 color: COLOR)
{
    // `p` itself is not `precise`; its multiply and add feed the `precise` output.
    float3 p = input.pos * input.scale + input.offset;
    outPos = float4(p, 1.0);
    // Not precise: these two ops must stay contraction-eligible.
    color = float4(input.offset * input.offset + input.scale, 1.0);
}

// Exactly the multiply and add behind `outPos` are decorated.
//OUTPARAM: OpDecorate %[[MUL:[A-Za-z0-9_]+]] NoContraction
//OUTPARAM: OpDecorate %[[ADD:[A-Za-z0-9_]+]] NoContraction
//OUTPARAM-NOT: OpDecorate %{{.*}} NoContraction
//OUTPARAM: %[[MUL]] = OpFMul %v3float
//OUTPARAM: %[[ADD]] = OpFAdd %v3float %[[MUL]]
//OUTPARAM: %[[POS:[A-Za-z0-9_]+]] = OpCompositeConstruct %v4float %[[ADD]]
//OUTPARAM: OpStore %gl_Position %[[POS]]

struct VSOut
{
    precise float4 pos : SV_Position;
    float4 color : COLOR;
};

VSOut structField(VSIn input)
{
    VSOut o;
    float3 p = input.pos * input.scale + input.offset;
    o.pos = float4(p, 1.0);
    o.color = float4(input.offset * input.offset + input.scale, 1.0);
    return o;
}

// The multiply and add behind the `precise` field are decorated. The sibling `color` field
// shares the local `o`, so its ops may be decorated too and are not checked.
//FIELD: OpDecorate %[[MUL:[A-Za-z0-9_]+]] NoContraction
//FIELD: OpDecorate %[[ADD:[A-Za-z0-9_]+]] NoContraction
//FIELD: %[[IN:[A-Za-z0-9_]+]] = OpLoad %v3float %input_pos
//FIELD: %[[MUL]] = OpFMul %v3float %[[IN]]
//FIELD: %[[ADD]] = OpFAdd %v3float %[[MUL]]

void swizzledWrite(VSIn input, out precise float4 outPos: SV_Position)
{
    // A partial write lowers to a swizzled store rather than a plain store.
    outPos.xyz = input.pos * input.scale + input.offset;
    outPos.w = 1.0;
}

//SWIZZLE-COUNT-2: OpDecorate %{{[A-Za-z0-9_]+}} NoContraction
//SWIZZLE-NOT: OpDecorate %{{.*}} NoContraction

struct PlainOut
{
    float4 pos : SV_Position;
    float4 color : COLOR;
};

void aggregateOutParam(VSIn input, out precise PlainOut o)
{
    o.pos = float4(input.pos * input.scale + input.offset, 1.0);
    o.color = float4(input.offset * input.offset + input.scale, 1.0);
}

// `precise` on the struct-typed parameter applies to every field, including the
// location-assigned `color` varying: all four ops are decorated.
//AGGREGATE-COUNT-4: OpDecorate %{{[A-Za-z0-9_]+}} NoContraction
//AGGREGATE-NOT: OpDecorate %{{.*}} NoContraction

// The GLSL backend prints the qualifier on the user-defined output.
//GLSL: precise layout(location = 0)
//GLSL-NEXT: out vec4 o_color_0;

void clipDistances(
    VSIn input,
    out float4 pos: SV_Position,
    out float clip0: SV_ClipDistance0,
    out precise float clip1: SV_ClipDistance1)
{
    pos = float4(input.offset * input.offset + input.scale, 1.0);
    clip0 = input.pos.x * input.scale.x + input.offset.x;
    clip1 = input.pos.y * input.scale.y + input.offset.y;
}

// Both clip distances share one `ClipDistance` array, which becomes `precise` even though
// the first parameter mapped into it is not, so the ops behind both elements are decorated;
// the `pos` ops are not.
//CLIP-COUNT-4: OpDecorate %{{[A-Za-z0-9_]+}} NoContraction
//CLIP-NOT: OpDecorate %{{.*}} NoContraction

StructuredBuffer<float4> inputBuffer;
RWStructuredBuffer<float4> outputBuffer;
groupshared precise float4 sharedValue;

[numthreads(1, 1, 1)]
void groupSharedVar()
{
    sharedValue = inputBuffer[0] * inputBuffer[1] + inputBuffer[2];
    GroupMemoryBarrierWithGroupSync();
    float4 fast = inputBuffer[3] * inputBuffer[4] + inputBuffer[5];
    outputBuffer[0] = sharedValue + fast;
}

// The multiply and add stored into the `precise` variable are decorated; `fast` and the
// final sum are not.
//SHARED-COUNT-2: OpDecorate %{{[A-Za-z0-9_]+}} NoContraction
//SHARED-NOT: OpDecorate %{{.*}} NoContraction
