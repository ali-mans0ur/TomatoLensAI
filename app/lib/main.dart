import 'dart:async';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const TomatoLeafDoctorApp());
}

class TomatoLeafDoctorApp extends StatelessWidget {
  const TomatoLeafDoctorApp({super.key});

  @override
  Widget build(BuildContext context) {
    const green = Color(0xFF176B45);
    return MaterialApp(
      title: 'TomatoLens AI',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(
          seedColor: green,
          brightness: Brightness.light,
          surface: const Color(0xFFF7FAF7),
        ),
        scaffoldBackgroundColor: const Color(0xFFF7FAF7),
        appBarTheme: const AppBarTheme(
          backgroundColor: Color(0xFFF7FAF7),
          foregroundColor: Color(0xFF163B2B),
          elevation: 0,
          centerTitle: false,
        ),
        cardTheme: CardThemeData(
          color: Colors.white,
          elevation: 0,
          margin: EdgeInsets.zero,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(22),
            side: const BorderSide(color: Color(0xFFE7EEE8)),
          ),
        ),
      ),
      home: const TomatoHomePage(),
    );
  }
}

class TomatoHomePage extends StatefulWidget {
  const TomatoHomePage({super.key});

  @override
  State<TomatoHomePage> createState() => _TomatoHomePageState();
}

class _TomatoHomePageState extends State<TomatoHomePage> {
  static const _modelAsset =
      'assets/models/tomato_leaf_disease.tflite';

  final ImagePicker _picker = ImagePicker();
  YOLO? _classifier;
  File? _selectedImage;
  List<LeafPrediction> _predictions = const [];
  bool _isLoadingModel = true;
  bool _isAnalyzing = false;
  String? _modelError;
  String? _analysisError;

  bool get _modelReady => _classifier != null && _modelError == null;

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  Future<void> _loadModel() async {
    setState(() {
      _isLoadingModel = true;
      _modelError = null;
    });

    YOLO? candidate;
    try {
      // Check the bundled asset first so a missing model produces a helpful UI
      // message instead of a native inference error.
      await rootBundle.load(_modelAsset);
      candidate = YOLO(
        modelPath: _modelAsset,
        task: YOLOTask.classify,
        useGpu: true,
        numItemsThreshold: 11,
      );
      final loaded = await candidate.loadModel();
      if (!loaded) {
        throw StateError('The YOLO model could not be loaded.');
      }
      if (!mounted) {
        await candidate.dispose();
        return;
      }
      _classifier = candidate;
      setState(() {
        _isLoadingModel = false;
        _modelError = null;
      });
    } catch (error) {
      if (candidate != null) {
        try {
          await candidate.dispose();
        } catch (_) {
          // Keep the original model-loading error for the user.
        }
      }
      if (!mounted) return;
      setState(() {
        _isLoadingModel = false;
        _modelError = error.toString();
      });
    }
  }

  Future<void> _chooseImage(ImageSource source) async {
    try {
      final picked = await _picker.pickImage(
        source: source,
        imageQuality: 95,
        maxWidth: 2048,
      );
      if (picked == null || !mounted) return;
      setState(() {
        _selectedImage = File(picked.path);
        _predictions = const [];
        _analysisError = null;
      });
    } catch (error) {
      if (!mounted) return;
      _showMessage('Could not open the image: $error');
    }
  }

  Future<void> _analyzeImage() async {
    final model = _classifier;
    final image = _selectedImage;
    if (model == null || image == null || _isAnalyzing) return;

    setState(() {
      _isAnalyzing = true;
      _analysisError = null;
      _predictions = const [];
    });

    try {
      final bytes = await image.readAsBytes();
      final output = await model.predict(
        bytes,
        confidenceThreshold: 0.0,
      );
      final rawItems = output['detections'] as List<dynamic>? ??
          const <dynamic>[];
      final parsed = rawItems.map(LeafPrediction.fromPlugin).toList()
        ..sort((a, b) => b.confidence.compareTo(a.confidence));

      if (parsed.isEmpty) {
        throw StateError(
          'The model returned no class scores. Check that the exported file '
          'is a YOLOv8 classification model.',
        );
      }
      if (!mounted) return;
      setState(() {
        _predictions = parsed.take(5).toList(growable: false);
        _isAnalyzing = false;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _isAnalyzing = false;
        _analysisError = error.toString();
      });
    }
  }

  void _showMessage(String message) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(message)),
    );
  }

  @override
  void dispose() {
    final model = _classifier;
    if (model != null) unawaited(model.dispose());
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final hasResult = _predictions.isNotEmpty;
    final topPrediction = hasResult ? _predictions.first : null;

    return Scaffold(
      appBar: AppBar(
        title: const Row(
          children: [
            Icon(Icons.eco_rounded, color: Color(0xFF176B45), size: 27),
            SizedBox(width: 9),
            Text(
              'TomatoLens AI',
              style: TextStyle(fontWeight: FontWeight.w800, fontSize: 19),
            ),
          ],
        ),
        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 16),
            child: _ModelStatus(loading: _isLoadingModel, ready: _modelReady),
          ),
        ],
      ),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.fromLTRB(18, 6, 18, 28),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const _HeroPanel(),
              const SizedBox(height: 18),
              const Text(
                'Check a tomato leaf',
                style: TextStyle(
                  fontSize: 20,
                  fontWeight: FontWeight.w800,
                  color: Color(0xFF183A2A),
                ),
              ),
              const SizedBox(height: 6),
              Text(
                'Take a clear photo or choose one from your gallery.',
                style: TextStyle(color: Colors.grey.shade700, height: 1.35),
              ),
              const SizedBox(height: 14),
              _ImagePickerPanel(
                image: _selectedImage,
                onCamera: () => _chooseImage(ImageSource.camera),
                onGallery: () => _chooseImage(ImageSource.gallery),
              ),
              const SizedBox(height: 14),
              if (_modelError != null) ...[
                _ModelSetupNotice(onRetry: _loadModel),
                const SizedBox(height: 14),
              ],
              if (_analysisError != null) ...[
                _ErrorNotice(message: _analysisError!),
                const SizedBox(height: 14),
              ],
              SizedBox(
                width: double.infinity,
                height: 54,
                child: FilledButton.icon(
                  onPressed: (_selectedImage != null &&
                          _modelReady &&
                          !_isAnalyzing)
                      ? _analyzeImage
                      : null,
                  icon: _isAnalyzing
                      ? const SizedBox(
                          width: 19,
                          height: 19,
                          child: CircularProgressIndicator(
                            strokeWidth: 2.2,
                            color: Colors.white,
                          ),
                        )
                      : const Icon(Icons.search_rounded),
                  label: Text(
                    _isAnalyzing ? 'Analyzing leaf...' : 'Analyze leaf',
                    style: const TextStyle(
                      fontWeight: FontWeight.w800,
                      fontSize: 16,
                    ),
                  ),
                ),
              ),
              if (hasResult && topPrediction != null) ...[
                const SizedBox(height: 22),
                _MainResultCard(
                  prediction: topPrediction,
                  allPredictions: _predictions,
                ),
              ],
              const SizedBox(height: 18),
              const _Disclaimer(),
            ],
          ),
        ),
      ),
    );
  }
}

class LeafPrediction {
  const LeafPrediction({
    required this.rawName,
    required this.confidence,
  });

  final String rawName;
  final double confidence;

  String get displayName => _friendlyClassName(rawName);

  factory LeafPrediction.fromPlugin(dynamic item) {
    if (item is! Map) {
      throw const FormatException('Unexpected classification result format.');
    }
    final map = Map<String, dynamic>.from(item);
    final name = (map['className'] ?? map['name'] ?? 'Unknown').toString();
    final score = map['confidence'];
    final confidence = score is num ? score.toDouble() : 0.0;
    return LeafPrediction(
      rawName: name,
      confidence: confidence.clamp(0.0, 1.0).toDouble(),
    );
  }
}

String _friendlyClassName(String value) {
  switch (value.trim()) {
    case 'Bacterial_spot':
      return 'Bacterial Spot';
    case 'Early_blight':
      return 'Early Blight';
    case 'Late_blight':
      return 'Late Blight';
    case 'Leaf_Mold':
      return 'Leaf Mold';
    case 'Septoria_leaf_spot':
      return 'Septoria Leaf Spot';
    case 'Spider_mites Two-spotted_spider_mite':
      return 'Spider Mites (Two-spotted Spider Mite)';
    case 'Target_Spot':
      return 'Target Spot';
    case 'Tomato_Yellow_Leaf_Curl_Virus':
      return 'Tomato Yellow Leaf Curl Virus';
    case 'Tomato_mosaic_virus':
      return 'Tomato Mosaic Virus';
    case 'healthy':
      return 'Healthy';
    case 'powdery_mildew':
      return 'Powdery Mildew';
    default:
      return value.replaceAll('_', ' ').trim();
  }
}

class _ModelStatus extends StatelessWidget {
  const _ModelStatus({required this.loading, required this.ready});

  final bool loading;
  final bool ready;

  @override
  Widget build(BuildContext context) {
    final color = ready
        ? const Color(0xFF176B45)
        : const Color(0xFF9A6A14);
    final label = loading ? 'Loading' : (ready ? 'Ready' : 'Model needed');
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.09),
        borderRadius: BorderRadius.circular(30),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (loading)
            SizedBox(
              width: 11,
              height: 11,
              child: CircularProgressIndicator(
                strokeWidth: 1.8,
                color: color,
              ),
            )
          else
            Icon(
              ready ? Icons.check_circle_rounded : Icons.info_rounded,
              size: 13,
              color: color,
            ),
          const SizedBox(width: 5),
          Text(
            label,
            style: TextStyle(
              color: color,
              fontSize: 11,
              fontWeight: FontWeight.w800,
            ),
          ),
        ],
      ),
    );
  }
}

class _HeroPanel extends StatelessWidget {
  const _HeroPanel();

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(20),
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(24),
        gradient: const LinearGradient(
          colors: [Color(0xFF145B3D), Color(0xFF247B4B)],
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
        ),
      ),
      child: const Row(
        children: [
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'A healthier tomato\nstarts with a leaf.',
                  style: TextStyle(
                    color: Colors.white,
                    fontSize: 22,
                    height: 1.2,
                    fontWeight: FontWeight.w900,
                  ),
                ),
                SizedBox(height: 9),
                Text(
                  'AI-powered screening for 11 tomato leaf classes.',
                  style: TextStyle(
                    color: Color(0xFFDCEFE2),
                    fontSize: 13,
                    height: 1.35,
                  ),
                ),
              ],
            ),
          ),
          SizedBox(width: 10),
          CircleAvatar(
            radius: 38,
            backgroundColor: Color(0x26FFFFFF),
            child: Icon(Icons.spa_rounded, color: Colors.white, size: 48),
          ),
        ],
      ),
    );
  }
}

class _ImagePickerPanel extends StatelessWidget {
  const _ImagePickerPanel({
    required this.image,
    required this.onCamera,
    required this.onGallery,
  });

  final File? image;
  final VoidCallback onCamera;
  final VoidCallback onGallery;

  @override
  Widget build(BuildContext context) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          children: [
            ClipRRect(
              borderRadius: BorderRadius.circular(17),
              child: AspectRatio(
                aspectRatio: 16 / 10,
                child: image == null
                    ? Container(
                        color: const Color(0xFFEAF2EB),
                        child: const Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            Icon(
                              Icons.add_a_photo_outlined,
                              size: 42,
                              color: Color(0xFF598369),
                            ),
                            SizedBox(height: 9),
                            Text(
                              'Your leaf photo will appear here',
                              style: TextStyle(
                                color: Color(0xFF4D6A58),
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          ],
                        ),
                      )
                    : Image.file(image!, fit: BoxFit.cover),
              ),
            ),
            const SizedBox(height: 12),
            Row(
              children: [
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: onCamera,
                    icon: const Icon(Icons.photo_camera_outlined),
                    label: const Text('Camera'),
                    style: OutlinedButton.styleFrom(
                      minimumSize: const Size.fromHeight(46),
                    ),
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: onGallery,
                    icon: const Icon(Icons.photo_library_outlined),
                    label: const Text('Gallery'),
                    style: OutlinedButton.styleFrom(
                      minimumSize: const Size.fromHeight(46),
                    ),
                  ),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

class _ModelSetupNotice extends StatelessWidget {
  const _ModelSetupNotice({required this.onRetry});

  final VoidCallback onRetry;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(15),
      decoration: BoxDecoration(
        color: const Color(0xFFFFF6E6),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: const Color(0xFFF0D9A9)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Row(
            children: [
              Icon(Icons.model_training_rounded, color: Color(0xFF8B5C11)),
              SizedBox(width: 8),
              Text(
                'Model file is not ready',
                style: TextStyle(
                  color: Color(0xFF704A10),
                  fontWeight: FontWeight.w800,
                ),
              ),
            ],
          ),
          const SizedBox(height: 7),
          const Text(
            'Export your trained model as LiteRT/TFLite and copy it to '
            'assets/models/tomato_leaf_disease.tflite. Then rebuild the app.',
            style: TextStyle(color: Color(0xFF765B2C), height: 1.4),
          ),
          const SizedBox(height: 10),
          Align(
            alignment: Alignment.centerRight,
            child: TextButton.icon(
              onPressed: onRetry,
              icon: const Icon(Icons.refresh_rounded, size: 18),
              label: const Text('Check again'),
            ),
          ),
        ],
      ),
    );
  }
}

class _ErrorNotice extends StatelessWidget {
  const _ErrorNotice({required this.message});

  final String message;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: const Color(0xFFFFEEEE),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Text(
        'Analysis could not be completed. $message',
        style: const TextStyle(color: Color(0xFF9D2929), height: 1.4),
      ),
    );
  }
}

class _MainResultCard extends StatelessWidget {
  const _MainResultCard({
    required this.prediction,
    required this.allPredictions,
  });

  final LeafPrediction prediction;
  final List<LeafPrediction> allPredictions;

  @override
  Widget build(BuildContext context) {
    final healthy = prediction.rawName.toLowerCase() == 'healthy';
    final primary = healthy
        ? const Color(0xFF176B45)
        : const Color(0xFFB74735);
    final background = healthy
        ? const Color(0xFFEAF5ED)
        : const Color(0xFFFFF0EC);

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(17),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text(
              'ANALYSIS RESULT',
              style: TextStyle(
                color: Color(0xFF718075),
                letterSpacing: 1.15,
                fontSize: 11,
                fontWeight: FontWeight.w900,
              ),
            ),
            const SizedBox(height: 11),
            Container(
              padding: const EdgeInsets.all(14),
              decoration: BoxDecoration(
                color: background,
                borderRadius: BorderRadius.circular(17),
              ),
              child: Row(
                children: [
                  CircleAvatar(
                    radius: 24,
                    backgroundColor: primary.withValues(alpha: 0.12),
                    child: Icon(
                      healthy ? Icons.check_rounded : Icons.health_and_safety,
                      color: primary,
                      size: 27,
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          healthy ? 'No disease class detected' : 'Possible condition',
                          style: TextStyle(
                            color: primary,
                            fontSize: 12,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                        const SizedBox(height: 3),
                        Text(
                          prediction.displayName,
                          style: const TextStyle(
                            color: Color(0xFF20372A),
                            fontSize: 18,
                            fontWeight: FontWeight.w900,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 16),
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                const Text(
                  'Model confidence',
                  style: TextStyle(fontWeight: FontWeight.w700),
                ),
                Text(
                  '${(prediction.confidence * 100).toStringAsFixed(1)}%',
                  style: TextStyle(
                    color: primary,
                    fontWeight: FontWeight.w900,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            ClipRRect(
              borderRadius: BorderRadius.circular(20),
              child: LinearProgressIndicator(
                value: prediction.confidence,
                minHeight: 9,
                color: primary,
                backgroundColor: const Color(0xFFE9EEE9),
              ),
            ),
            if (allPredictions.length > 1) ...[
              const SizedBox(height: 19),
              const Text(
                'Other model predictions',
                style: TextStyle(
                  fontSize: 14,
                  fontWeight: FontWeight.w800,
                ),
              ),
              const SizedBox(height: 9),
              for (final item in allPredictions.skip(1).take(4))
                _PredictionRow(prediction: item),
            ],
            const SizedBox(height: 13),
            Text(
              healthy
                  ? 'Keep monitoring the plant and continue regular care.'
                  : 'Check the leaf symptoms and consider advice from a local '
                    'agricultural specialist before applying treatment.',
              style: const TextStyle(
                color: Color(0xFF647268),
                height: 1.4,
                fontSize: 12,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _PredictionRow extends StatelessWidget {
  const _PredictionRow({required this.prediction});

  final LeafPrediction prediction;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 9),
      child: Row(
        children: [
          Expanded(
            child: Text(
              prediction.displayName,
              style: const TextStyle(
                color: Color(0xFF536458),
                fontSize: 12,
              ),
            ),
          ),
          const SizedBox(width: 10),
          SizedBox(
            width: 104,
            child: ClipRRect(
              borderRadius: BorderRadius.circular(10),
              child: LinearProgressIndicator(
                value: prediction.confidence,
                minHeight: 6,
                backgroundColor: const Color(0xFFE9EEE9),
                color: const Color(0xFF679978),
              ),
            ),
          ),
          const SizedBox(width: 8),
          SizedBox(
            width: 43,
            child: Text(
              '${(prediction.confidence * 100).toStringAsFixed(0)}%',
              textAlign: TextAlign.end,
              style: const TextStyle(
                fontSize: 11,
                fontWeight: FontWeight.w800,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _Disclaimer extends StatelessWidget {
  const _Disclaimer();

  @override
  Widget build(BuildContext context) {
    return const Padding(
      padding: EdgeInsets.symmetric(horizontal: 3),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(Icons.info_outline_rounded, size: 17, color: Color(0xFF829087)),
          SizedBox(width: 8),
          Expanded(
            child: Text(
              'This app is a screening aid, not a professional diagnosis. '
              'Results depend on photo quality and the training data. Use a '
              'clear image of one tomato leaf and confirm important decisions '
              'with an agricultural specialist.',
              style: TextStyle(
                color: Color(0xFF78857B),
                fontSize: 11,
                height: 1.45,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
