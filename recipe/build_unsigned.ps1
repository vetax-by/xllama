$ErrorActionPreference = 'Stop'
$root = (Resolve-Path 'product').Path
$out = Join-Path $env:GITHUB_WORKSPACE 'result'
if (Test-Path $out) { throw 'exclusive output exists' }
New-Item -ItemType Directory $out | Out-Null
Set-Location $root
function Run-Native([string]$Exe, [string[]]$Argv) {
    & $Exe @Argv
    if ($LASTEXITCODE -ne 0) { throw "native command failed: $Exe ($LASTEXITCODE)" }
}
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$msbuild = & $vswhere -latest -requires Microsoft.Component.MSBuild -find 'MSBuild\**\Bin\MSBuild.exe' | Select-Object -First 1
if (-not $msbuild) { throw 'MSBuild unavailable' }
$sdk = "${env:ProgramFiles(x86)}\Windows Kits\10\Include\10.0.22621.0"
if (-not (Test-Path $sdk)) { throw 'exact SDK22621 absent: no retarget/install' }
# Build only the two Reader tests from this exact source tree. The desktop
# smoke exercises Win32 and BCrypt on a three-byte scratch file.
$native = Join-Path $env:RUNNER_TEMP 'reader-native'
if (Test-Path $native) { throw 'exclusive test directory exists' }
New-Item -ItemType Directory $native | Out-Null
@'
cmake_minimum_required(VERSION 3.22)
project(readerchecks LANGUAGES CXX)
enable_testing()
add_subdirectory("${PRODUCT}/tests/windows/held-reader" smoke)
add_executable(staged-reader "${PRODUCT}/tests/test_staged_reader.cpp")
target_compile_features(staged-reader PRIVATE cxx_std_17)
add_test(NAME staged-reader COMMAND staged-reader)
set_tests_properties(staged-reader PROPERTIES TIMEOUT 30)
'@ | Set-Content -LiteralPath (Join-Path $native 'CMakeLists.txt') -Encoding utf8
$tree = Join-Path $native 'build'
Run-Native cmake @('-S',$native,'-B',$tree,'-G','Visual Studio 17 2022','-A','x64','-T','v143',
    '-DCMAKE_SYSTEM_VERSION=10.0.22621.0',"-DPRODUCT:PATH=$root")
Run-Native cmake @('--build',$tree,'--config','Release','--parallel','2')
$junit = Join-Path $out 'reader-tests.xml'
Run-Native ctest @('--test-dir',$tree,'-C','Release','-V','--no-tests=error','--output-junit',$junit)
$cases = @(([xml](Get-Content -LiteralPath $junit -Raw)).SelectNodes('/testsuite/testcase'))
if ($cases.Count -ne 2) { throw 'expected two Reader tests' }
foreach ($name in @('held-reader','staged-reader')) {
    $matched = @($cases | Where-Object { $_.GetAttribute('name') -ceq $name })
    if ($matched.Count -ne 1 -or $matched[0].GetAttribute('status') -cne 'run' -or
        $matched[0].SelectSingleNode('failure|error|skipped')) { throw "missing or failed Reader test: $name" }
    Write-Host "READER_TEST passed $name"
}
$expectedPkgs = @{
    'Microsoft.Windows.CppWinRT'='2.0.240405.15'
    'Microsoft.AI.DirectML'='1.15.4'
    'Microsoft.ML.OnnxRuntime.DirectML'='1.24.4'
    'Microsoft.ML.OnnxRuntimeGenAI.DirectML'='0.14.1'
}
$pkgs = ([xml](Get-Content uwp/packages.config)).packages.package
if ($pkgs.Count -ne 4) { throw 'package count changed' }
foreach ($p in $pkgs) { if ($expectedPkgs[$p.id] -ne $p.version) { throw 'package version changed' } }
# No source build script: that script creates/exports a test PFX automatically.
Run-Native nuget @('restore','uwp/packages.config','-PackagesDirectory','uwp/packages','-NonInteractive','-Source','https://api.nuget.org/v3/index.json')
$vendorPins = @(
    @{name='onnxruntime.dll'; sha='f3c2e1cc9a61f67db2dbf45bef626e6e299490548fae5f6f22f89d441e77391e'; dir='vendor/onnxruntime-patched/win-x64'; pkg='Microsoft.ML.OnnxRuntime.DirectML.1.24.4'},
    @{name='onnxruntime-genai.dll'; sha='711a9538a9cd848e5d41a0dd25e67bb8632e5e69287496797b68c7b29d44d8b4'; dir='vendor/onnxruntime-genai-patched/win-x64'; pkg='Microsoft.ML.OnnxRuntimeGenAI.DirectML.0.14.1'}
)
foreach ($v in $vendorPins) {
    $file = Join-Path $v.dir $v.name
    if ((Get-FileHash $file -Algorithm SHA256).Hash.ToLowerInvariant() -ne $v.sha) { throw 'vendor SHA mismatch' }
    Copy-Item $file "uwp/packages/$($v.pkg)/runtimes/win-x64/native/$($v.name)" -Force
}

$crt = Get-ChildItem -Directory -Path "${env:ProgramFiles}\Microsoft Visual Studio\2022\*\VC\Redist\MSVC\*\x64\Microsoft.VC143.CRT" |
    Sort-Object FullName -Descending | Select-Object -First 1
if (-not $crt) { throw 'desktop CRT redist missing' }
foreach ($name in @('MSVCP140.dll','MSVCP140_1.dll','VCRUNTIME140.dll','VCRUNTIME140_1.dll')) {
    Copy-Item (Join-Path $crt.FullName $name) (Join-Path 'uwp' $name)
}
$expected = [ordered]@{
    Configuration='Release'; Platform='x64'; PlatformToolset='v143'; WindowsTargetPlatformVersion='10.0.22621.0'
    XllamaBackend='unified'; XllamaStoreSku='false'; XllamaMoeStreaming='true'; XllamaExpectedStream='true'
    AppxPackageSigningEnabled='false'; SignAssembly='false'; AppxSymbolPackageEnabled='false'; AppxBundle='Never'
}
$common = @('/m:2','/nologo')
foreach ($k in $expected.Keys) { $common += "/p:$k=$($expected[$k])" }
$watch = [Diagnostics.Stopwatch]::StartNew()
foreach ($project in @('uwp/ggml-uwp.vcxproj','uwp/llama-common-uwp.vcxproj')) {
    Run-Native $msbuild (@($project) + $common + @('/p:GenerateAppxPackageOnBuild=false'))
}
$app = $common + @('/p:GenerateAppxPackageOnBuild=true')
$expected.GenerateAppxPackageOnBuild='true'
$expected.XllamaStreamDefine='XLLAMA_UWP_READER=1;XLLAMA_MOE_STREAMING=1;'
$expected.XllamaOrtDefine='XLLAMA_USE_ORT=1;'
$expected.XllamaLlamaDefine='XLLAMA_USE_LLAMA=1;'
$q = '-getProperty:' + ($expected.Keys -join ',')
$raw = & $msbuild 'uwp/xllama.vcxproj' @app $q
if ($LASTEXITCODE) { throw 'MSBuild property query failed' }
$properties = (($raw -join [Environment]::NewLine) | ConvertFrom-Json).Properties
foreach ($k in $expected.Keys) {
    if ($properties.$k -cne $expected[$k]) { throw "evaluated $k mismatch" }
    Write-Host "MSBUILD $k=$($properties.$k)"
}
$log = Join-Path $env:RUNNER_TEMP 'streaming-reader-app.log'
Run-Native $msbuild (@('uwp/xllama.sln') + $app + @("/flp:logfile=$log;verbosity=normal;encoding=UTF-8"))
$watch.Stop()
$lines = Get-Content -LiteralPath $log -Encoding utf8
$selection = @($lines | Where-Object { $_ -match 'CPU chat enabled=true units=' })
$compiler = @($lines | Where-Object { $_ -match '(?i)\bcl\.exe\b' -and $_ -match 'XLLAMA_UWP_READER=1' -and $_ -match 'XLLAMA_MOE_STREAMING=1' })
$units = @('moe_expert_stream.cpp','windows_held_reader.cpp','stream_owner.cpp')
foreach ($unit in $units) {
    if (!($selection -match [regex]::Escape($unit)) -or !($compiler -match [regex]::Escape($unit))) { throw "no stream build evidence for $unit" }
    Write-Host "CL_STREAM_UNIT $unit"
}
if ($lines -match '(?i)\bsigntool\.exe\b') { throw 'unexpected signer invocation' }
$packages = @(Get-ChildItem 'uwp/AppPackages' -Recurse -File | Where-Object {
    $_.Extension -in '.msix','.appx' -and $_.FullName -notmatch '[\\/]Dependencies[\\/]'
})
if ($packages.Count -ne 1 -or $packages[0].Extension -ne '.msix' -or $packages[0].Length -gt 400MB) { throw 'expected one MSIX <=400MiB' }
$file = $packages[0].FullName
Run-Native python @('scripts/compile-shaders.py','--check-msix',$file)
$zip = [IO.Compression.ZipFile]::OpenRead($file)
try {
    foreach ($entry in $zip.Entries) {
        if ($entry.FullName -match '(?i)\.(pfx|cer|p12|pem|key|p7x|gguf|safetensors|pdb|log)$') { throw 'forbidden MSIX member' }
    }
    $reader = [IO.StreamReader]::new($zip.GetEntry('AppxManifest.xml').Open())
    try { $identity = ([xml]($reader.ReadToEnd())).Package.Identity } finally { $reader.Dispose() }
    if ($identity.Name -cne 'GianlucaMazza.xllama' -or $identity.Publisher -cne 'CN=xllama-dev' -or
        $identity.Version -cne '1.16.0.0' -or $identity.ProcessorArchitecture -cne 'x64') { throw 'dev identity mismatch' }
    foreach ($v in $vendorPins) {
        $stream = $zip.GetEntry($v.name).Open()
        try { if ((Get-FileHash -InputStream $stream).Hash -ne $v.sha) { throw 'MSIX vendor mismatch' } } finally { $stream.Dispose() }
    }
} finally { $zip.Dispose() }
Run-Native git @('diff','--ignore-submodules=all','--exit-code','--quiet')
Run-Native git @('-C','llama.cpp','diff','--exit-code','--quiet')
$record = [ordered]@{
    schema='streaming-reader-unsigned-v1'; run=$env:GITHUB_RUN_ID; attempt=$env:GITHUB_RUN_ATTEMPT; job=$env:GITHUB_JOB
    head=$env:GITHUB_SHA; source_sha256=$env:SELECTED_SOURCE_LOCK; base=(git rev-parse HEAD); tree=(git write-tree)
    llama=(git -C llama.cpp rev-parse HEAD); patched_llama_tree=(git -C llama.cpp write-tree)
    patch_sha256=(Get-FileHash ../operator/recipe/FULL.patch).Hash.ToLowerInvariant()
    runner_image=$env:ImageVersion; msbuild=$properties; units=$units; patched_vendor=$vendorPins
    build_seconds=$watch.Elapsed.TotalSeconds; signed=$false; deploy=$false; model_runs=0
    reader_tests=@{passed=@('held-reader','staged-reader');sha256=(Get-FileHash $junit).Hash.ToLowerInvariant()}
    package=@{name=$packages[0].Name;bytes=$packages[0].Length;sha256=(Get-FileHash $file).Hash.ToLowerInvariant()}
    dependencies=@(Get-ChildItem uwp/packages -Recurse -File -Filter '*.nupkg' | ForEach-Object {
        @{name=$_.Name;bytes=$_.Length;sha256=(Get-FileHash $_.FullName).Hash.ToLowerInvariant()}
    })
}
Copy-Item -LiteralPath $file -Destination $out
$record | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $out 'BUILD-RECEIPT.json') -Encoding utf8
Write-Host "UNSIGNED_MSIX $($record.package.sha256) $($record.package.bytes)"
