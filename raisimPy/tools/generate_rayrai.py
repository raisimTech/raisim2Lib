"""Generate checked-in nanobind definitions from the public Rayrai declaration inventory.

Run extract_rayrai_api.py after SDK header changes, then run this script. Neither
Clang nor generation is needed for a normal CMake build.
"""
from pathlib import Path
import json, re, collections, argparse, keyword
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check",action="store_true",help="Check generated files without changing them")
options=parser.parse_args()
outdated=[]
def save(path,text):
 if not path.exists() or path.read_text()!=text:
  outdated.append(str(path))
  if not options.check:path.write_text(text)
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'raisimPy/rayrai/generated'
records=json.loads((OUT.parent/'api.json').read_text())
index={r['name']:r for r in records if r['kind'] not in ('FunctionDecl','FunctionTemplate')}
GPU=set('raisin::RayraiWindow raisin::Camera raisin::Light raisin::Visuals raisin::InstancedVisuals raisin::PointCloud raisin::CoordinateFrame raisin::CameraFrustum OpenGLMesh Shader raisin::RayraiGlobalAsset raisin::RaisimObject raisin::RayraiWindow::SynchronousMeshLoadingScope raisin::RayraiWindow::VisualMeshBuilder raisin::SensorBatchRenderer'.split())
# These are renderer implementation components, not the application interface.
SPAN_ENTRY_POINTS={('raisin::InstancedVisuals','setPreparedMeshLodsFromData')}
# Members whose native form cannot be exposed safely.
EXCLUDED_MEMBERS={
 ('OpenGLMesh','immutableGeometryToken'):'Internal cache identity for immutable geometry',
 ('raisin::Camera','lensRemapPlan'):'Internal lens-remap plan of the renderer',
 ('raisin::SensorBatchRenderer','lidarRangeImage'):'The renderer does not report the image size; read the scan with writeLidarToSensor() and SpinningLidar.getScan()',
}
INTERNAL=set('raisin::ScopedTightPixelUnpack raisin::CloudTextures raisin::SkyAtmosphereSystem raisin::WeightedOitSystem raisin::ScreenSpaceRefractionSystem raisin::ScreenSpaceDepthCopySystem raisin::LensDropletCompositeSystem raisin::RayraiWindow::ExternalFrameCache raisin::RayraiWindow::StaticSceneLayerCache'.split())
# Diagnostics are exposed as a dictionary by the path tracing adapter.
INTERNAL.add('raisin::PathTracingDiagnostics')
def public(r):
 q=r['name']
 if not r.get('public',True) or q in INTERNAL or q.startswith(('rayrai_detail::','raisin::rayrai_internal::','raisim::')):return False
 for p in index:
  if q.startswith(p+'::') and (not index[p].get('public',True) or p in INTERNAL):return False
 return True
classes=sorted((r for r in index.values() if public(r)),key=lambda r:(r['name'].count('::'),r['name']))
value_names={r['name'] for r in classes if r['kind']!='EnumDecl' and r['name'] not in GPU}
# MeshLodChain owns GPU meshes; its lifetime follows the renderer.
GPU.add('raisin::RayraiGlobalAsset::MeshLodChain');value_names.discard('raisin::RayraiGlobalAsset::MeshLodChain')

def quote(s):return json.dumps(s,ensure_ascii=True)
def short(q):return q.split('::')[-1]
def py_path(q):return q.removeprefix('raisin::').split('::')
def scope(q):
 p=py_path(q)[:-1];return 'm'+''.join('.attr('+quote(n)+')' for n in p)
def binding_type(q):
 return 'RenderOverridesValue' if q=='raisin::RayraiWindow::RenderOverrides' else (f'Handle<{q}>' if q in GPU else q)
def bound(q):
 t=binding_type(q)
 return f'bound_class<{t}>({scope(q)}, {quote(short(q))})'

def bare(t):return re.sub(r'^(const )|[ &]+$','',t).strip()
def ctype(info):
 t=info['canonical']
 original=info['type']
 # Preserve platform-sized aliases: libclang's Linux canonical unsigned long
 # is not size_t/uint64_t on Windows. Qualify nested record names canonically.
 for alias in ('size_t','uint64_t','uintmax_t'):
  if re.search(r'\b'+alias+r'\b',original):
   t=re.sub(r'\bunsigned long\b','std::'+alias,t)
 if 'std::chrono::' in original:
  return original
 return t

def default_expr(a,q):
 d=a['source'].split('=',1)[1].strip()
 if d=='nullptr':return 'py::none()'
 t=bare(ctype(a))
 if d.startswith('{'):d=f'{binding_type(t) if t in index else t}{d}'
 for name in ['PrimitiveTopology','RenderMode','SensorStorageMode','ThreadingMode','VisibilityRangeFadeMode']:
  if d.startswith(name+'::'):d=q+'::'+d
 return d

def arg_annotation(a,q):
 n=a['name'] or 'value'
 suffix='.none()' if a['canonical'].endswith(' *') and a['canonical']!='const char *' else ''
 if '=' not in a['source']:return f'py::arg({quote(n)})'+suffix
 d=default_expr(a,q)
 return f'py::arg({quote(n)})'+suffix+f' = {d}'

manual={
 'raisin::RayraiWindow':{'createOffscreenGlContext','makeOffscreenContextCurrent','detachOffscreenGlContext','updateSingleChannelTexture','setExternalFont','getExternalFont','debugObjectFor','modelHandle','swapWorld','invalidateExternalFrameCache','setWeatherThunderCallback','setTargetVisual','renderThermal','renderEvents'},
 'raisin::Camera':{'getRawImage','readSceneColorBgra','readLinearDepth','readSegmentation','readSceneColorRgbaAsync','readLinearDepthAsync','readReturnStrength','readNormals','readSceneLuminance'},
 'raisin::SensorBatchRenderer':{'addWorld','addDepthCamera','addRgbCamera','addSegmentationCamera','addSpinningLidar','depthImage','rgbImage','segmentationImages'},
 'raisin::GaussianSplatChunk':{'boundsMin','boundsMax'},
 'raisin::countingSortGaussianSplatKeys':{'countingSortGaussianSplatKeys'},
 'raisin::makeGaussianSplatCollision':{'makeGaussianSplatCollision'},
 'raisin::addGaussianSplatCollision':{'addGaussianSplatCollision'},
 'raisin::makeGaussianSplatCollisionMesh':{'makeGaussianSplatCollisionMesh'},
 'raisin::InstancedVisuals':{'addInstances'},
 'raisin::assimp::loadModelSceneAsync':{'loadModelSceneAsync'},
}
mounted_members = {
 'raisin::RayraiWindow': {'mountedLightCount', 'setRemoteMountedLights'},
 'raisin::AdditionalLight': {'range'},
 'raisin::PhysicsSnapshot': {'mountedLights'},
}
tracing_members = {
 'raisin::RayraiWindow': {'setPathTracingSettings', 'pathTracingSampleCount', 'renderPathTracingExposureSample',
                         'pathTracingDiagnostics', 'setSurfaceAndBounceSettings'},
 'raisin::RenderQualitySettings': {'pathTracingEnabled', 'pathTracingSamples', 'pathTracingMaxSamples',
    'pathTracingMaxBounces', 'pathTracingApertureRadius', 'pathTracingSeed', 'pathTracingDenoise',
    'pathTracingRevision', 'pathTracingTextureBudgetMiB', 'surfaceVariation', 'surfaceDust', 'surfaceStaining',
    'surfaceWaterline', 'surfaceFeatureSize', 'cameraIrradianceStrength', 'cameraIrradianceRadius'},
}
for group in (mounted_members, tracing_members):
 for q, names in group.items():
  manual.setdefault(q,set()).update(names)
# Native pointer-only/internal fields cannot safely carry ownership into Python.
opaque_fields={'captureGeometry','worldIdentity','importer','scene','texturePrefetch'}
coverage=[];definitions=[];declarations=[];aliases=[]
def needs_scene_lights(q,name):
 return q.removeprefix('raisin::').split('::')[0] in ('GridPointLight','PointLightGrid','PrecipitationCover','PrecipitationRoof') or (
    q=='raisin::RayraiWindow' and name in ('setPrecipitationRoofs','setPointLightGrid','pointLightGridSize','setWeatherAnimationTimeSeconds'))

def sdk_guard(q,code,name=''):
 if needs_scene_lights(q,name):
  return '#if RAISIMPY_HAS_SCENE_LIGHTS_AND_WEATHER\n'+code+'\n#endif'
 return code

traits='// Generated by tools/generate_rayrai.py.\n'
for q in sorted(GPU):traits+=f'template<> inline constexpr bool gpu_type<{q}> = true;\n'
for q in sorted(value_names):traits+=sdk_guard(q,f'template<> inline constexpr bool value_type<{q}> = true;')+'\n'
save(OUT/'traits.inc',traits)
# Namespaces that occur in public application types.
declarations.append('m.def_submodule("assimp"); m.def_submodule("color");')
for r in classes:
 q=r['name'];s=scope(q);n=quote(short(q));k=r['kind']
 if k=='EnumDecl':
  line=f'py::enum_<{q}>({s}, {n})'
  for m in r['members']:
   if m['kind']=='EnumConstantDecl':line+=f'.value({quote(m["name"]+"_" if keyword.iskeyword(m["name"]) else m["name"])}, {q}::{m["name"]})'
  declarations.append(line+';')
 elif q!='raisin::RayraiWindow':
  declarations.append(sdk_guard(q,f'py::class_<'+binding_type(q)+f'>({s}, {n});'))
 # Convenient module-level aliases for settings nested in Window.
 if q.startswith('raisin::RayraiWindow::'):
  aliases.append(f'm.attr({n}) = {s}.attr({n});')

def python_name(q,m):
 name=m['name'].split('::')[-1]
 if q=='raisin::RayraiGlobalAsset' and name=='getMeshes' and len(m.get('args',[]))==2:
  return 'getMeshesWithCanonicalKey'
 if q=='raisin::assimp::loadModel' and len(m.get('args',[]))==2:
  return 'loadModelWithSourceFiles'
 return name+'_' if keyword.iskeyword(name) else name

def log(q,m,status,reason=''):
 coverage.append({'class':q,'name':m['name'],'kind':m['kind'],'signature':m.get('canonical',m.get('type','')),'status':status,**({'python_name':python_name(q,m)}if python_name(q,m)!=m['name']else{}),**({'reason':reason}if reason else{})})
 if m['name'] in mounted_members.get(q,()):coverage[-1]['requires']='mounted_lights'
 if m['name'] in tracing_members.get(q,()):coverage[-1]['requires']='path_tracing'
 if needs_scene_lights(q,m['name']):coverage[-1]['requires']='scene_lights_and_weather'

for q in sorted(INTERNAL):
 if q in index:
  log(q,{'name':short(q),'kind':index[q]['kind'],'type':q},'excluded','Native renderer implementation record; may contain unmanaged GPU or context pointers')

def emit_method(q,m,free=False):
 name=m['name'].split('::')[-1]
 if m.get('deleted') or name.startswith('operator') :
  log(q,m,'excluded','C++ assignment, deleted, or move-only overload');return
 if name in manual.get(q,set()):log(q,m,'manual');return
 if (q,name) in EXCLUDED_MEMBERS:
  log(q,m,'excluded',EXCLUDED_MEMBERS[(q,name)]);return
 if (q,name) in SPAN_ENTRY_POINTS:
  log(q,m,'excluded','Pointer/count entry point behind the bound std::span overload');return
 if q in value_names and any(re.search(r'(?<![\w:])'+re.escape(g)+r'(?![\w:])',m.get('resultcanonical','')) for g in GPU):
  raise SystemExit('Unmanaged GPU return requires an adapter: '+q+'::'+name)
 if any('rayrai_internal::' in a['canonical'] for a in m['args']):
  log(q,m,'excluded','Private renderer acceleration interface');return
 if q=='raisin::RayraiWindow' and name=='importVisualScene' and any('ImportVisualSceneOptions' in a['canonical'] for a in m['args']):
  log(q,m,'manual');return
 static=m.get('static',False) or free
 args=[];ann=[];callargs=[];setup=[];output=[]
 for i,a in enumerate(m['args']):
  t=ctype(a);v='a'+str(i);n=a['name']or('value'+str(i));b=bare(t)
  if 'basic_ostream' in t:
   setup.append(f'std::ostringstream {v};');callargs.append(v);output.append(f'py::cast({v}.str())');continue
  isout=t.endswith(' &') and not t.startswith('const ') and (b.startswith(('glm::','std::vector<','std::array<')) or b in ('bool','int','float','double','unsigned int','unsigned long','std::size_t','std::uint64_t','std::uintmax_t','long long','raisim::Shape::Type'))
  inout = name in ('RemoveInvalidHeightmapTriangles','accumulateIrradiance','deringIrradiance','prepareImportedModelGeometry')
  if inout:isout=False
  stringptr=t in ('std::basic_string<char> *',)
  if isout or stringptr:
   ot=t.removesuffix(' &').removesuffix(' *')
   setup.append(f'{ot} {v}{{}};');callargs.append('&'+v if stringptr else v);output.append(f'wrap(state,{v})');continue
  if 'std::function<Vertex *' in t:
   log(q,m,'excluded','Internal heightmap row allocator callback');return
  if '*' in t and not(t.endswith(' *') and (b.removesuffix(' *').removeprefix('const ') in index or t.startswith(('raisim::','const raisim::')) or t=='const char *')):
   log(q,m,'unsupported','Needs a typed buffer adapter: '+t);return
  if 'shared_ptr<const void>' in t or 'std::future<' in t or 'std::function<Vertex *' in t:
   log(q,m,'excluded','Internal async importer/row-allocation interface');return
  args.append(f'Arg<{t}> {v}');ann.append(arg_annotation({**a,'name':n},q));setup.append(f'decltype(auto) n{i}=unwrap<{t}>({v},state);');callargs.append(f'std::move(n{i})' if t.endswith(' &&') else f'n{i}')
  if inout and t.endswith(' &') and not t.startswith('const '):output.append(f'wrap(state,n{i})')
 params=[]
 if not static:params.append((f'Handle<{q}>&' if q in GPU else q+'&')+' self')
 params+=args
 if free:
  needs_gl = any(g in m['resultcanonical'] for g in GPU) or name.startswith('GenMesh') or q.startswith('raisin::assimp::') and name in ('loadModel','finishImportedModelScene','prepareImportedModelScene','prepareImportedModelGeometry') or name in ('loadCachedMeshPreprocessLods','storeCachedMeshPreprocessLods')
  context='auto state=current_state(); Guard guard(state,'+str(needs_gl).lower()+');'
  call=q+'('+', '.join(callargs)+')'
 elif static:
  pure=not(q in GPU or q=='raisin::PbrEnvironment') or name.startswith(('default','recommend','analyze','smooth','renderLuminance','renderCloudDebug','renderRainDebug','renderSnowDebug','transformRgba','renderCalibration','loadReflectionProbeSidecar','loadEnvironmentSidecar','loadWeatherSidecar','save','writeReflectionProbeSidecar','writeEnvironmentSidecar','writeWeatherSidecar','reflectionProbeCaptureFrame')) or name in ('binaryCacheStats','resetBinaryCacheStats','setBinaryCacheConfig','canonicalMeshKey')
  context=f'auto state=current_state(); Guard guard(state,{str(not pure).lower()});'
  call=q+'::'+name+'('+', '.join(callargs)+')'
 else:
  context='auto state=self.state; Guard guard(state);' if q in GPU else 'auto state=current_state(); Guard guard(state,false);'
  if q=='raisin::RayraiWindow' and (name in ('update','swapWorld','updateObjectLists','clearPhysicsSnapshot','setObjectHidden','debugObjectFor','pickWithExternalCamera','measureSpinningLidarSingleDrawGPU') or name.startswith(('renderWith','renderDepth','capture'))):context+=' WorldLock world_lock(state);'
  call=('self.get().'if q in GPU else 'self.')+name+'('+', '.join(callargs)+')'
 if q=='raisin::Camera' and name=='postProcessDoF' and m['args'][-1]['name']=='tiledDecals':
  call='post_process_dof(self.get(), '+callargs[-1]+', '+', '.join(callargs[:-1])+')'
 if name=='textureUvTransform':
  setup.insert(0,'if(a0==raisin::Material::TextureSlot::Count)throw std::invalid_argument("Count is not a texture UV slot");')
 result=m['resultcanonical'];body=context+' '+ ' '.join(setup)
 if bare(result) in GPU and not result.endswith((' &',' *')):
  body+=f' auto result=own(state,std::shared_ptr<{result}>(new {result}({call})));'
  ret='py::cast(result)'
 elif result=='void':body+=f' {call};';ret=None
 else:body+=f' decltype(auto) result={call};';ret='wrap(state,result)'
 if q=='raisin::RayraiWindow' and name=='swapWorld':body+=' state->invalidate_borrowed(); state->target_visual.reset(); state->world=a0;'
 if output:
  expr=([ret]if ret else[])+output;body+=' return py::make_tuple('+','.join(expr)+');'
 else:body+=' return '+(ret or 'py::none()')+';'
 doc=m.get('comment','')+'\nC++: '+m.get('type','')
 if output:doc+='\nReturns a tuple containing the native result (when present) followed by output parameters.'
 extra=', '+', '.join(ann)if ann else''
 extra+=', '+quote(doc)
 if free:
  path=q.removeprefix('raisin::').split('::');sc='m'+''.join('.attr('+quote(p)+')'for p in path[:-1]);target=f'py::borrow<py::module_>({sc})'
  line=f'{target}.def({quote(python_name(q,m))}, []({", ".join(params)}) {{ {body} }}{extra});'
 else:
  line=f'{bound(q)}.'+('def_static'if static else'def')+f'({quote(python_name(q,m))}, []({", ".join(params)}) {{ {body} }}{extra});'
 definitions.append(sdk_guard(q,line,name) if q=='raisin::RayraiWindow' else line);log(q,m,'generated')

for r in classes:
 q=r['name']
 if r['kind']=='EnumDecl':continue
 first_definition=len(definitions)
 ctor_members=[m for m in r['members']if m['kind']=='CXXConstructor' and not m.get('deleted')]
 if q in GPU and not ctor_members:
  definitions.append(f'{bound(q)}.def("__init__", [](Handle<{q}>* self, const Viewer& viewer) {{ Guard guard(viewer.state); new(self) Handle<{q}>(own(viewer.state, std::make_shared<{q}>())); }}, py::arg("viewer"));')
 if q in value_names and not ctor_members:
  definitions.append(f'{{auto c={bound(q)}; default_constructor(c);}}')
 seen_ctor=set()
 for m in r['members']:
  k=m['kind'];n=m['name'];t=m.get('canonical','')
  if k=='FieldDecl' and n in manual.get(q,set()):
   log(q,m,'manual');continue
  if k=='FieldDecl':
   if q=='raisin::RayraiWindow::ImportVisualSceneOptions' and n=='report':
    log(q,m,'excluded','Passed as an explicit report argument to importVisualScene');continue
   if q not in GPU and q!='raisin::RayraiWindow::RenderOverrides' and any(re.search(r'(?<![\w:])'+re.escape(g)+r'(?![\w:])',t) for g in GPU):
    raise SystemExit('Unmanaged GPU data member requires an adapter: '+q+'::'+n)
   if n in opaque_fields or q=='raisin::assimp::AsyncModelLoadResult' and n=='geometry' or q.startswith('raisin::Physics') and n in ('world','object') or 'void>' in t or 'rayrai_internal::' in t:
    log(q,m,'excluded','Opaque implementation ownership token');continue
   if q in GPU and ('std::' in t and any(g in t for g in GPU)):
    pass
   definitions.append(f'{{auto c={bound(q)}; field(c,{quote(n+"_" if keyword.iskeyword(n) else n)}, &{q}::{n});}}');log(q,m,'generated')
  elif k=='VarDecl' and 'constexpr' in m['source']:
   definitions.append(f'{scope(q)}.attr({quote(short(q))}).attr({quote(n)})=py::cast({q}::{n});');log(q,m,'generated')
  elif k=='TypeAliasDecl' and t in index and public(index[t]):
   pp=py_path(t);expr='m'+''.join('.attr('+quote(p)+')'for p in pp)
   aliases.append(f'{scope(q)}.attr({quote(short(q))}).attr({quote(n)})={expr};');log(q,m,'generated')
  elif k=='CXXMethod':emit_method(q,m)
  elif k=='CXXConstructor':
   if q=='raisin::RayraiWindow':log(q,m,'manual');continue
   if m.get('deleted') or any(bare(a['canonical'])==q for a in m['args']):log(q,m,'excluded','Deleted/copy/move constructor');continue
   sig=tuple(a['canonical'] for a in m['args'])
   if sig in seen_ctor:continue
   seen_ctor.add(sig)
   params=[];ann=[];call=[];ctor_setup=[]
   for i,a in enumerate(m['args']):
    params.append(f'Arg<{ctype(a)}> a{i}');ann.append(arg_annotation({**a,'name':a['name']or('value'+str(i))},q));ctor_setup.append(f'decltype(auto) n{i}=unwrap<{ctype(a)}>(a{i},state);');call.append(f'std::move(n{i})' if ctype(a).endswith(' &&') else f'n{i}')
   if q in GPU:
    params=['Handle<'+q+'>* self','const Viewer& viewer']+params;ann=['py::arg("viewer")']+ann
    body=f'auto state=viewer.state; Guard guard(state); '+ ' '.join(ctor_setup)+ f' auto value=std::shared_ptr<{q}>(new {q}('+', '.join(call)+')); new(self) Handle<'+q+'>(own(state,std::move(value)));'
   else:
    params=[q+'* self']+params;body='auto state=current_state(); Guard guard(state,false); '+ ' '.join(ctor_setup)+' new(self) '+q+'('+', '.join(call)+');'
   definitions.append(f'{bound(q)}.def("__init__", []({", ".join(params)}){{ {body} }}'+(', '+', '.join(ann)if ann else'')+');');log(q,m,'generated')

 for i in range(first_definition,len(definitions)):
  definitions[i]=sdk_guard(q,definitions[i])

# Public utility functions that are part of the same shipped interface.
for r in records:
 if r['kind']=='FunctionTemplate' and public(r):
  if r['name']=='raisin::syncRaisimCameraPose':
   log(r['name'],{**r,'name':short(r['name'])},'manual','RGB and depth camera instantiations')
  else:
   log(r['name'],r,'excluded','Generic C++ template; concrete public types and overloads are bound')
 if r['kind']!='FunctionDecl' or not public(r):continue
 q=r['name'];r={**r,'name':short(q),'kind':'FunctionDecl','static':True,'comment':'','canonical':r['type']}
 emit_method(q,r,True)

# Keep translation units small enough for ordinary workstation builds.
def write_group(prefix,lines,chunk):
 names=[]
 for i,start in enumerate(range(0,len(lines),chunk)):
  fn=f'{prefix}_{i:03d}';names.append(fn)
  save(OUT/(fn+'.cpp'),'// Generated by tools/generate_rayrai.py; do not edit.\n#include "conversion.hpp"\nnamespace rayrai_py {\nvoid '+fn+'(py::module_& m) {\n'+ '\n'.join(lines[start:start+chunk])+'\n}\n}\n')
 return names
names1=write_group('declare',declarations,35)
names2=write_group('define',definitions,55)
expected={name+'.cpp' for name in names1+names2}|{'bindings.cpp'}
for path in OUT.glob('*.cpp'):
 if path.name not in expected:
  outdated.append(str(path))
  if not options.check:path.unlink()
save(OUT/'bindings.cpp','// Generated by tools/generate_rayrai.py; do not edit.\n#include "conversion.hpp"\nnamespace rayrai_py {\n'+''.join('void '+n+'(py::module_&);\n'for n in names1+names2)+'void declare_generated(py::module_& m){\n'+''.join(n+'(m);\n'for n in names1)+'\n'.join(aliases)+'\n}\nvoid define_generated(py::module_& m){\n'+''.join(n+'(m);\n'for n in names2)+'}\n}\n')
save(OUT.parent/'coverage.json',json.dumps(coverage,indent=2)+'\n')
if options.check and outdated:raise SystemExit('Outdated generated files: '+', '.join(outdated))
print('Types:',len(classes),'Members:',collections.Counter(x['status']for x in coverage),'Translation units:',len(names1+names2)+1)
for x in coverage:
 if x['status']=='unsupported':print('UNSUPPORTED',x['class'],x['name'],x['reason'])
