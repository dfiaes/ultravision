; UltraVision Windows Installer (Inno Setup 6)
; Ref: docs/ultravision-m0-spec.md (Critério D8 / Tarefa S-02)

#define MyAppName "UltraVision"
#ifndef MyAppVersion
  #define MyAppVersion "0.1.0"
#endif
#ifndef BundleModels
  #define BundleModels "1"
#endif
#ifndef BundleCuda
  #define BundleCuda "0"
#endif
#ifndef UseLatestHf
  #define UseLatestHf "0"
#endif
#ifndef OutputBaseName
  #if BundleModels == "1"
    #if BundleCuda == "1"
      #define OutputBaseName "UltraVision-Setup-CUDA"
    #else
      #define OutputBaseName "UltraVision-Setup"
    #endif
  #else
    #define OutputBaseName "UltraVision-Setup-Online"
  #endif
#endif
#define MyAppPublisher "UltraVision Contributors"
#define MyAppExeName "uv-app.exe"
#define MyAppCliName "uv-cli.exe"
#define MyAppMutexName "Local\\UltraVision-app"

[Setup]
AppId={{8D6D4A7E-5D9F-4C4B-9C4E-3A1F0E8B2D01}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
VersionInfoVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\UltraVision
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
UsePreviousAppDir=yes
UsePreviousTasks=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename={#OutputBaseName}
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
AppMutex={#MyAppMutexName}
CloseApplications=yes
CloseApplicationsFilter=uv-app.exe,uv-cli.exe
RestartApplications=yes
UninstallDisplayIcon={app}\{#MyAppExeName}
SetupIconFile=..\assets\ultravision.ico

[Languages]
Name: "portuguese"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\target\release\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\target\release\{#MyAppCliName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\models\manifest.json"; DestDir: "{app}\models"; Flags: ignoreversion
Source: "..\models\onnxruntime.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\models\onnxruntime_providers_shared.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
#if BundleModels == "1"
  #if BundleCuda == "1"
Source: "..\models\*"; DestDir: "{app}\models"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist
  #else
Source: "..\models\*"; DestDir: "{app}\models"; Excludes: "cuda,cuda\*"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist
  #endif
#endif
Source: "setup-dependencies.ps1"; DestDir: "{app}"; Flags: ignoreversion

[InstallDelete]
; Clean previous {app}\models completely (removes legacy/stub .onnx files from older versions) before installing fresh models,
; without touching user library data in %LOCALAPPDATA%\UltraVision.
Type: filesandordirs; Name: "{app}\models"

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
#if BundleModels == "1"
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\setup-dependencies.ps1"" -AppDir ""{app}"" -InstallMode offline"; StatusMsg: "Configurando dependências (FFmpeg, OCR e Modelos de IA)..."; Flags: runhidden waituntilterminated
#else
  #if UseLatestHf == "1"
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\setup-dependencies.ps1"" -AppDir ""{app}"" -InstallMode online -LatestHf"; StatusMsg: "Baixando modelos de IA mais recentes do Hugging Face (pode levar alguns minutos)..."; Flags: waituntilterminated
  #else
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\setup-dependencies.ps1"" -AppDir ""{app}"" -InstallMode online"; StatusMsg: "Baixando modelos de IA do Hugging Face (pode levar alguns minutos)..."; Flags: waituntilterminated
  #endif
#endif
Filename: "{app}\{#MyAppExeName}"; Description: "Iniciar UltraVision agora"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\models"

[Code]
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  ResultCode: Integer;
begin
  // Ensure older versions without matching Restart Manager / mutex hooks are cleanly stopped before replacing binaries.
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM uv-app.exe /T', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM uv-cli.exe /T', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Result := '';
end;
